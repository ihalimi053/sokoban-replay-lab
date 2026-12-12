"""Bounded remote paired SFT worker; checkpoint helpers also have a CPU restore gate."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def state_hash(value):
    h = hashlib.sha256()

    def visit(v):
        if hasattr(v, "detach"):
            t = v.detach().cpu().contiguous()
            h.update(str((str(t.dtype), tuple(t.shape))).encode())
            h.update(t.view(-1).view(__import__("torch").uint8).numpy().tobytes())
        elif hasattr(v, "tobytes") and hasattr(v, "dtype"):
            h.update(str((str(v.dtype), v.shape)).encode())
            h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                visit(k)
                visit(v[k])
        elif isinstance(v, list | tuple):
            h.update(type(v).__name__.encode())
            for x in v:
                visit(x)
        else:
            h.update(repr(v).encode() + b"\0")

    visit(value)
    return h.hexdigest()


def capture(model, optimizer, scheduler, torch, numpy, peft):
    return {
        "adapter": {
            k: v.detach().cpu().clone() for k, v in peft.get_peft_model_state_dict(model).items()
        },
        "optimizer": __import__("copy").deepcopy(optimizer.state_dict()),
        "scheduler": __import__("copy").deepcopy(scheduler.state_dict()),
        "python_rng": random.getstate(),
        "numpy_rng": numpy.random.get_state(),
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": [s.clone() for s in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def restore(state, model, optimizer, scheduler, torch, numpy, peft):
    peft.set_peft_model_state_dict(model, state["adapter"])
    # Scheduler is constructed before optimizer restore; restoring optimizer last
    # avoids a constructor overwriting its saved learning rate.
    scheduler.load_state_dict(state["scheduler"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    numpy.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    actual = capture(model, optimizer, scheduler, torch, numpy, peft)
    if state_hash(actual) != state_hash(state):
        raise RuntimeError("Adapter/optimizer/scheduler/RNG restore mismatch")
    return state_hash(actual)


def cpu_resume_gate(out):
    import types

    import numpy
    import torch

    assert not torch.cuda.is_available(), "CPU resume gate requires CUDA hidden"
    random.seed(81)
    numpy.random.seed(81)
    torch.manual_seed(81)
    model = torch.nn.Linear(3, 2)
    peft = types.SimpleNamespace(
        get_peft_model_state_dict=lambda m: m.state_dict(),
        set_peft_model_state_dict=lambda m, s: m.load_state_dict(s),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    def step():
        optimizer.zero_grad()
        x = torch.randn(4, 3) * random.random() + float(numpy.random.rand())
        model(x).square().mean().backward()
        optimizer.step()
        scheduler.step()

    step()
    initial = capture(model, optimizer, scheduler, torch, numpy, peft)
    torch.save(initial, Path(out) / "resume-test.pt")
    step()
    expected = capture(model, optimizer, scheduler, torch, numpy, peft)
    loaded = torch.load(Path(out) / "resume-test.pt", map_location="cpu", weights_only=False)
    restored = restore(loaded, model, optimizer, scheduler, torch, numpy, peft)
    step()
    actual = capture(model, optimizer, scheduler, torch, numpy, peft)
    assert state_hash(expected) == state_hash(actual)
    write(
        Path(out) / "cpu-resume.json",
        {
            "status": "PASS",
            "initial_sha256": restored,
            "next_update_exact": True,
            "full_state_sha256": state_hash(actual),
        },
    )
    print("CPU actual AdamW/scheduler/Python+NumPy+Torch resume and next update exact")


def run(root, out, seed):
    import numpy
    import torch

    from sokoban.fresh_reset import batches
    from sokoban.hf_policy import HFPolicy
    from sokoban.policies import GenerationLimits, Message
    from sokoban.reward import RewardConfig
    from sokoban.rollout import RolloutConfig, rollout, verify_trajectory
    from sokoban.sft_data import SFTExample, causal_parts
    from sokoban.sft_eval import measure
    from sokoban.sft_train import action_loss

    out.mkdir(exist_ok=False)
    started = time.monotonic()
    deadline = started + 7200

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("Frozen pair wall cap7200s")

    plan = json.loads((root / "plan.json").read_text())
    b = json.loads((root / "baseline.json").read_text())
    assert seed in plan["seeds"] and plan["no_test"] and plan["grpo_paused"]
    for name, expected in json.loads((root / "input-manifest.json").read_text()).items():
        assert sha(root / name) == expected, name
    assert torch.cuda.is_available() and torch.__version__ == plan["expected_torch"]
    assert torch.cuda.get_device_name(0) == "Tesla T4"
    x = torch.ones(4, device="cuda")
    assert (x + x).tolist() == [2.0] * 4
    torch.cuda.synchronize()
    del x
    versions = {}
    for spec in plan["packages"]:
        package, expected = spec.split("==")
        module = importlib.import_module(package.replace("-", "_"))
        actual = importlib.metadata.version(package)
        assert actual == expected
        assert Path(module.__file__).resolve().is_relative_to(Path("/tmp/sokoban-paired-deps"))
        if package != "regex":
            assert module.__version__ == expected
        versions[package] = {
            "metadata_version": actual,
            "import_version": getattr(module, "__version__", None),
            "import_file": module.__file__,
        }
    write(
        out / "environment.json",
        {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_file": torch.__file__,
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "packages": versions,
        },
    )
    peft = importlib.import_module("peft")

    def examples(name):
        made = []
        for line in (root / name).read_text().splitlines():
            e = json.loads(line)
            e["input_ids"] = tuple(e["input_ids"])
            e["labels"] = tuple(e["labels"])
            e = SFTExample(**e)
            causal_parts(e)
            assert len(e.input_ids) <= 2048
            made.append(e)
        return made

    first = examples("pass1.jsonl")
    arms = {a: examples("pass2-" + a + ".jsonl") for a in ["A", "B"]}
    assert len(first) == 1153 and len(arms["A"]) == len(arms["B"]) == 993
    for a, c in zip(arms["A"], arms["B"], strict=True):
        assert (a.origin, a.family, a.turn, a.action) == (c.origin, c.family, c.turn, c.action)
        assert a.labels[a.prompt_length :] == c.labels[c.prompt_length :]
    levels = [
        json.loads(line) for line in (root / "validation-starts.jsonl").read_text().splitlines()
    ]
    probes = [
        json.loads(line) for line in (root / "validation-probes.jsonl").read_text().splitlines()
    ]
    assert (
        len(levels) == 40
        and 0 < len(probes) <= 40
        and all(level["split"] == "validation" for level in levels + probes)
    )
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    policy = HFPolicy(str(root / "model"), seed)
    model = peft.get_peft_model(policy.model, peft.LoraConfig(**plan["lora"]))
    policy.model = model
    parameters = [p for n, p in model.named_parameters() if p.requires_grad]
    assert parameters and all(p.dtype == torch.float32 for p in parameters)
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(
        parameters,
        lr=plan["optimizer"]["learning_rate"],
        weight_decay=plan["optimizer"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    initial = capture(model, optimizer, scheduler, torch, numpy, peft)
    model.save_pretrained(
        out / "initial-adapter", safe_serialization=True, save_embedding_layers=False
    )
    initial_hash = state_hash(initial)
    del initial
    exposure = {}

    def train(data, order, name):
        model.train()
        model.config.use_cache = False
        torch.cuda.reset_peak_memory_stats()
        phase = time.monotonic()
        tokens = 0
        steps = []
        for batch in batches(order, 4):
            check()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            tick = time.monotonic()
            for index in batch:
                loss = action_loss(model, data[index], torch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Nonfinite loss")
                losses.append(loss.item())
                (loss / len(batch)).backward()
                tokens += len(data[index].input_ids) - 1
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            if not any(
                p.grad is not None and torch.count_nonzero(p.grad).item() for p in parameters
            ):
                raise RuntimeError("No nonzero gradient")
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            if any(not torch.isfinite(p).all().item() for p in parameters):
                raise RuntimeError("Nonfinite adapter")
            row = {
                "phase": name,
                "indices": batch,
                "loss": sum(losses) / len(batch),
                "norm": norm.item(),
                "scheduler_epoch": scheduler.last_epoch,
                "seconds": time.monotonic() - tick,
            }
            with (out / "steps.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            steps.append(row)
            if len(steps) % 25 == 0:
                print(
                    json.dumps(
                        {"phase": name, "updates": len(steps), "seconds": time.monotonic() - phase}
                    ),
                    flush=True,
                )
        exposure[name] = {
            "examples": len(order),
            "input_tokens": tokens,
            "supervised_tokens": 2 * len(order),
            "optimizer_updates": len(steps),
            "seconds": time.monotonic() - phase,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        write(out / "exposure.json", exposure)

    order = plan["orders"][str(seed)]
    train(first, order["pass1"], "shared-pass1")
    shared = capture(model, optimizer, scheduler, torch, numpy, peft)
    shared_hash = state_hash(shared)
    shared_path = out / "shared-training-state.pt"
    torch.save(shared, shared_path)
    model.save_pretrained(
        out / "shared-adapter", safe_serialization=True, save_embedding_layers=False
    )
    shared_file_sha = sha(shared_path)
    write(
        out / "pair-provenance.json",
        {
            "seed": seed,
            "initial_adapter_state_sha256": initial_hash,
            "shared_state_sha256": shared_hash,
            "shared_file_sha256": shared_file_sha,
            "plan_sha256": sha(root / "plan.json"),
            "arm_start_hashes": {},
        },
    )
    del shared
    results = {}
    for arm in plan["arm_order"]:
        check()
        loaded = torch.load(shared_path, map_location="cpu", weights_only=False)
        assert sha(shared_path) == shared_file_sha
        restored = restore(loaded, model, optimizer, scheduler, torch, numpy, peft)
        assert restored == shared_hash
        del loaded
        provenance = json.loads((out / "pair-provenance.json").read_text())
        provenance["arm_start_hashes"][arm] = restored
        write(out / "pair-provenance.json", provenance)
        train(arms[arm], order["pass2"], "pass2-" + arm)
        final = capture(model, optimizer, scheduler, torch, numpy, peft)
        torch.save(final, out / ("final-training-state-" + arm + ".pt"))
        del final
        checkpoint = out / ("adapter-" + arm)
        model.eval()
        model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
        expected = {
            k: v.detach().cpu().clone() for k, v in peft.get_peft_model_state_dict(model).items()
        }
        from safetensors.torch import load_file

        saved = load_file(str(checkpoint / "adapter_model.safetensors"))
        assert saved.keys() == expected.keys() and all(
            torch.equal(saved[k], expected[k]) for k in saved
        )
        # Actual file reload into the same frozen base adapter, then confirm loss.
        with torch.inference_mode():
            expected_loss = action_loss(model, first[0], torch).item()
        peft.set_peft_model_state_dict(model, saved)
        with torch.inference_mode():
            actual_loss = action_loss(model, first[0], torch).item()
        assert math.isfinite(actual_loss) and abs(actual_loss - expected_loss) <= 0.01
        del expected, saved
        model.eval()
        model.config.use_cache = True
        torch.cuda.reset_peak_memory_stats()
        eval_start = time.monotonic()
        trajectories = []
        rows = []
        with (out / ("episodes-" + arm + ".jsonl")).open("x") as stream:
            for level in levels:
                check()
                t = rollout(
                    level["board"],
                    policy,
                    RolloutConfig(**b["rollout"]),
                    RewardConfig(**b["rewards"]),
                    b["system_prompt"],
                )
                verify_trajectory(t.to_json())
                trajectories.append(t)
                row = {"level": level["board_sha256"], "trajectory": json.loads(t.to_json())}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
        probe_rows = []
        for probe in probes:
            check()
            messages = [Message(**m) for m in probe["messages"]]
            assert len(messages) == 2 and messages[0].content == b["system_prompt"]
            g = policy.generate(
                messages,
                GenerationLimits(
                    b["rollout"]["max_new_tokens"],
                    b["rollout"]["max_prompt_tokens"],
                    b["rollout"]["total_token_budget"],
                ),
            )
            action = g.text.strip()
            probe_rows.append(
                {
                    "origin": probe["origin"],
                    "board": probe["board"],
                    "generation": __import__("dataclasses").asdict(g),
                    "optimal": action in probe["scoring_only"]["good_actions"],
                    "invalid": action not in "UDLR" or len(action) != 1,
                }
            )
        write(out / ("probes-" + arm + ".json"), probe_rows)
        results[arm] = {
            "validation": measure(trajectories),
            "secondary_optimal": sum(p["optimal"] for p in probe_rows),
            "secondary_invalid": sum(p["invalid"] for p in probe_rows),
            "secondary_count": len(probes),
            "eval_seconds": time.monotonic() - eval_start,
            "prompt_tokens": sum(t.prompt_tokens for t in trajectories),
            "output_tokens": sum(t.output_tokens for t in trajectories),
            "probe_prompt_tokens": sum(len(p["generation"]["prompt_ids"]) for p in probe_rows),
            "probe_output_tokens": sum(len(p["generation"]["completion_ids"]) for p in probe_rows),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "reload_loss": actual_loss,
            "checkpoint_sha256": sha(checkpoint / "adapter_model.safetensors"),
        }
        write(
            out / "metrics.json",
            {
                "seed": seed,
                "results": results,
                "exposure": exposure,
                "seconds": time.monotonic() - started,
                "status": "COMPLETE" if arm == "B" else "PARTIAL",
                "test_access": False,
            },
        )
        assert sha(shared_path) == shared_file_sha
    print("PAIR_COMPLETE", seed, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu-resume-gate", action="store_true")
    args = parser.parse_args()
    if args.cpu_resume_gate:
        args.out.mkdir(parents=True, exist_ok=False)
        cpu_resume_gate(args.out)
        return
    if not Path("/content").is_dir() or not (
        os.environ.get("COLAB_RELEASE_TAG") or importlib.util.find_spec("google.colab")
    ):
        raise SystemExit("REMOTE COLAB ONLY: localGPU forbidden")
    try:
        run(args.root, args.out, args.seed)
    except BaseException as e:
        if args.out.exists():
            write(args.out / "failure.json", {"error": repr(e), "status": "BLOCKED"})
        raise
    finally:
        if args.out.exists():
            write(
                args.out / "output-manifest.json",
                {
                    str(p.relative_to(args.out)): sha(p)
                    for p in args.out.rglob("*")
                    if p.is_file() and p.name != "output-manifest.json"
                },
            )


if __name__ == "__main__":
    main()
