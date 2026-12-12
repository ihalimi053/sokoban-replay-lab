"""Run one bounded continuation pair and save all evaluation replays."""

import argparse
import importlib
import importlib.metadata
import json
import math
import os
import random
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from fresh_reset_job import capture, restore, sha, state_hash, write

from sokoban.hf_policy import HFPolicy
from sokoban.policies import GenerationLimits, Message
from sokoban.reward import RewardConfig
from sokoban.rollout import RolloutConfig, rollout, verify_trajectory
from sokoban.sft_data import SFTExample, causal_parts
from sokoban.sft_train import action_loss


def run(root, out, seed):
    import numpy
    import peft
    import torch
    from safetensors.torch import load_file

    started = time.monotonic()
    plan = json.loads((root / "plan.json").read_text())
    baseline = json.loads((root / "baseline.json").read_text())
    assert seed in plan["seeds"] and plan["no_test"] and plan["grpo_paused"]
    manifest = root / "input-manifest.json"
    for name, expected in json.loads(manifest.read_text()).items():
        assert sha(root / name) == expected, name
    assert torch.cuda.is_available() and torch.__version__ == plan["expected_torch"]
    assert torch.cuda.get_device_name(0) == "Tesla T4"
    versions = {}
    for spec in plan["packages"]:
        name, version = spec.split("==")
        module = importlib.import_module(name.replace("-", "_"))
        assert importlib.metadata.version(name) == version
        assert Path(module.__file__).resolve().is_relative_to("/tmp/sokoban-paired-deps")
        if name != "regex":
            assert module.__version__ == version
        versions[name] = {
            "metadata": version,
            "version": getattr(module, "__version__", None),
            "file": module.__file__,
        }

    out.mkdir(exist_ok=False)
    stats = {
        "seed": seed,
        "python": sys.version,
        "torch": torch.__version__,
        "torch_file": torch.__file__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "packages": versions,
        "plan_sha256": sha(root / "plan.json"),
        "input_manifest_sha256": sha(manifest),
        "training": {},
        "evaluation": {},
        "arm_start_hashes": {},
    }
    write(out / "pair.json", stats)

    def check():
        if time.monotonic() - started >= plan["worker_wall_seconds"] - 15:
            raise TimeoutError("Pair reached its cooperative wall limit")

    training = {}
    for name, expected in [("ordinary", 64), ("control", 33), ("recovery", 33)]:
        rows = json.loads((root / (name + ".json")).read_text())
        assert len(rows) == expected
        training[name] = [
            SFTExample(**(e | {"input_ids": tuple(e["input_ids"]), "labels": tuple(e["labels"])}))
            for e in rows
        ]
        for example in training[name]:
            _, targets = causal_parts(example)
            assert len(targets) == 2 and len(example.input_ids) <= plan["context_cap"]
    assert all(
        c.origin == t.origin for c, t in zip(training["control"], training["recovery"], strict=True)
    )
    levels = [
        json.loads(line) for line in (root / "validation-starts.jsonl").read_text().splitlines()
    ]
    assert len(levels) == 40 and all(level["split"] == "validation" for level in levels)
    probes = json.loads((root / "rehearsal-inputs.json").read_text())
    assert len(probes) == 33
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    policy = HFPolicy(str(root / "model"), seed)
    adapter = root / "adapters" / str(seed)
    before_file = adapter / "adapter_model.safetensors"
    before_sha = sha(before_file)
    assert before_sha == plan["references"][str(seed)]["adapter_sha256"]
    before_weights = load_file(str(before_file))
    policy.model = peft.PeftModel.from_pretrained(policy.model, adapter, is_trainable=True)
    model = policy.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    parameters = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert "lora_" in name and p.dtype == torch.float32
            parameters.append(p)
    assert parameters

    def check_adapter(expected):
        actual = peft.get_peft_model_state_dict(model)
        assert actual.keys() == expected.keys()
        assert all(torch.equal(v.detach().cpu(), expected[k]) for k, v in actual.items())

    check_adapter(before_weights)
    stats["before_adapter_sha256"] = before_sha
    stats["decode_config"] = policy.decode_config.to_dict()
    optimizer = torch.optim.AdamW(
        parameters, lr=plan["learning_rate"], weight_decay=plan["weight_decay"]
    )
    assert not optimizer.state
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    stats["initial_state_sha256"] = state_hash(
        capture(model, optimizer, scheduler, torch, numpy, peft)
    )

    def resources():
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }

    def train(phase, order):
        began = time.monotonic()
        model.train()
        model.config.use_cache = False
        torch.cuda.reset_peak_memory_stats()
        tokens = steps = 0
        size = plan["accumulation"]
        with (out / "steps.jsonl").open("a") as log:
            for i in range(0, len(order), size):
                check()
                batch = order[i : i + size]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for index in batch:
                    e = training[phase][index]
                    loss = action_loss(model, e, torch)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError("Nonfinite action loss")
                    (loss / len(batch)).backward()
                    losses.append(loss.item())
                    tokens += len(e.input_ids) - 1
                norm = torch.nn.utils.clip_grad_norm_(
                    parameters, plan["gradient_clip"], error_if_nonfinite=True
                ).item()
                if norm <= 0:
                    raise RuntimeError("Zero adapter gradient")
                optimizer.step()
                scheduler.step()
                torch.cuda.synchronize()
                if any(not torch.isfinite(p).all().item() for p in parameters):
                    raise RuntimeError("Nonfinite adapter weights")
                steps += 1
                log.write(
                    json.dumps(
                        {
                            "phase": phase,
                            "indices": batch,
                            "loss": sum(losses) / len(batch),
                            "grad_norm": norm,
                            "scheduler_step": scheduler.last_epoch,
                            "learning_rate": optimizer.param_groups[0]["lr"],
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
                log.flush()
        stats["training"][phase] = {
            "examples": len(order),
            "causal_input_tokens": tokens,
            "supervised_tokens": 2 * len(order),
            "updates": steps,
            "seconds": time.monotonic() - began,
            **resources(),
        }
        write(out / "pair.json", stats)

    def evaluate(arm):
        began = time.monotonic()
        model.eval()
        model.config.use_cache = True
        torch.cuda.reset_peak_memory_stats()
        solved = tokens = generated = 0
        with (out / ("episodes-" + arm + ".jsonl")).open("x") as stream:
            for level in levels:
                check()
                t = rollout(
                    level["board"],
                    policy,
                    RolloutConfig(**baseline["rollout"]),
                    RewardConfig(**baseline["rewards"]),
                    baseline["system_prompt"],
                )
                encoded = t.to_json()
                verify_trajectory(encoded)
                stream.write(
                    json.dumps({"level": level["board_sha256"], "trajectory": json.loads(encoded)})
                    + "\n"
                )
                stream.flush()
                solved += t.solved
                tokens += t.prompt_tokens
                generated += t.output_tokens
        stats["evaluation"][arm] = {
            "episodes": len(levels),
            "solved": solved,
            "prompt_tokens": tokens,
            "generated_tokens": generated,
            "seconds": time.monotonic() - began,
            **resources(),
        }
        write(out / "pair.json", stats)

    orders = plan["orders"][str(seed)]
    assert sorted(orders["ordinary"]) == list(range(64))
    assert sorted(orders["additional"]) == sorted(list(range(33)) * 2)
    train("ordinary", orders["ordinary"])
    assert scheduler.last_epoch == plan["common_updates"]
    shared = capture(model, optimizer, scheduler, torch, numpy, peft)
    stats["shared_state_sha256"] = state_hash(shared)
    shared_path = out / "shared-state.pt"
    torch.save(shared, shared_path)
    del shared
    stats["shared_file_sha256"] = sha(shared_path)
    stats["checkpoint"] = {}
    for arm in ("control", "recovery"):
        assert sha(shared_path) == stats["shared_file_sha256"]
        shared = torch.load(shared_path, weights_only=False, map_location="cpu")
        stats["arm_start_hashes"][arm] = restore(
            shared, model, optimizer, scheduler, torch, numpy, peft
        )
        assert stats["arm_start_hashes"][arm] == stats["shared_state_sha256"]
        train(arm, orders["additional"])
        assert scheduler.last_epoch == plan["common_updates"] + plan["additional_updates"]
        final = capture(model, optimizer, scheduler, torch, numpy, peft)
        assert state_hash(final["adapter"]) != state_hash(shared["adapter"])
        del shared
        torch.save(final, out / ("final-state-" + arm + ".pt"))
        model.eval()
        checkpoint = out / ("adapter-" + arm)
        model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
        file = checkpoint / "adapter_model.safetensors"
        saved = load_file(str(file))
        assert state_hash(saved) == state_hash(final["adapter"])
        with torch.inference_mode():
            original_loss = action_loss(model, training["ordinary"][0], torch).item()
        peft.set_peft_model_state_dict(model, saved)
        check_adapter(saved)
        with torch.inference_mode():
            reloaded_loss = action_loss(model, training["ordinary"][0], torch).item()
        assert math.isfinite(reloaded_loss) and abs(original_loss - reloaded_loss) <= 0.01
        stats["checkpoint"][arm] = {
            "adapter_sha256": sha(file),
            "state_sha256": state_hash(final),
            "original_loss": original_loss,
            "reload_loss": reloaded_loss,
        }
        del final, saved
        evaluate(arm)

    # Both free-play arms complete before any rehearsal probe.
    for arm in ("before", "control", "recovery"):
        check()
        if arm == "before":
            weights = before_weights
        else:
            weights = load_file(str(out / ("adapter-" + arm) / "adapter_model.safetensors"))
        peft.set_peft_model_state_dict(model, weights)
        check_adapter(weights)
        model.eval()
        model.config.use_cache = True
        outputs = []
        for i, probe in enumerate(probes):
            e = training["recovery"][i]
            g = policy.generate(
                tuple(Message(**m) for m in probe["history"]), GenerationLimits(**probe["limits"])
            )
            assert g.prompt == e.prompt and g.prompt_ids == e.input_ids[: e.prompt_length]
            outputs.append({"slot": i, "generation": asdict(g)})
        write(out / ("rehearsal-" + arm + ".json"), outputs)
    assert sha(before_file) == before_sha
    stats.update(status="COMPLETE", seconds=time.monotonic() - started)
    write(out / "pair.json", stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if not Path("/content").is_dir() or not (
        os.environ.get("COLAB_RELEASE_TAG") or importlib.util.find_spec("google.colab")
    ):
        raise SystemExit("Colab runtime required")
    run(args.root, args.out, args.seed)


if __name__ == "__main__":
    main()
