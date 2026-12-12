"""Prepare, measure, and deliberately memorize eight frozen training demonstrations."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import random
import resource
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .collection import board_hash
from .grpo_pilot import verified_download
from .grpo_reference import parameter_hash, token_statistics
from .hf_policy import HFPolicy
from .memorization import Oracle, failure_report
from .model_baseline import digest, source_fingerprints
from .policies import Generation, GenerationLimits, Message
from .reward import RewardAdapter, RewardConfig
from .rollout import RolloutConfig, observation_message, rollout, verify_trajectory
from .sft_data import SFTExample, build_examples, load_examples, train_records
from .sft_train import action_loss, save_and_verify

ROOT = Path("results/memorization-v1")
CONFIG = Path("configs/memorization-v1.json")


def config() -> tuple[dict[str, Any], dict[str, Any]]:
    c = json.loads(CONFIG.read_text())
    if (
        c["optimizer_steps"] != 512
        or c["gradient_accumulation"] != 4
        or c["learning_rate"] != 2e-4
        or c["loop_seconds"] != 550
        or c["hard_train_seconds"] != 600
        or c["hard_eval_seconds"] != 600
        or c["sequence_cap"] != 1024
        or not c["stop_after_prompt1"]
    ):
        raise ValueError("Frozen diagnostic scope changed")
    if digest(Path(c["selection"])) != c["selection_sha256"]:
        raise ValueError("Frozen selection changed")
    if digest(Path(c["baseline_config"])) != c["baseline_config_sha256"]:
        raise ValueError("Original evaluator changed")
    if digest(Path(c["initial_sft"]) / "adapter_model.safetensors") != c["initial_sft_sha256"]:
        raise ValueError("Accepted SFT changed")
    return c, json.loads(Path(c["baseline_config"]).read_text())


def write(path: Path, obj: Any) -> None:
    temp = path.with_suffix(".pending.json")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def prepare() -> None:
    c, baseline = config()
    if (ROOT / "prepared.json").exists():
        raise ValueError("Do not regenerate frozen data")
    selection = json.loads(Path(c["selection"]).read_text())
    parents = {
        r["board_sha256"]: r for r in train_records(Path("data/generated/cpu-v1/levels.jsonl"))
    }
    levels = selection["levels"]
    if len(levels) != 8 or len({r["family"] for r in levels}) != 8:
        raise ValueError("Eight distinct train families required")
    if any(r != parents[r["board_sha256"]] for r in levels):
        raise ValueError("Selection differs from training parents")
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        verified_download(baseline)["snapshot"], local_files_only=True, trust_remote_code=False
    )
    examples: list[SFTExample] = []
    states: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    oracle = Oracle()
    for r in levels:
        made, encoded, dropped = build_examples(r, tokenizer, baseline, c["sequence_cap"])
        if dropped or len(made) != r["solution_length"]:
            raise ValueError("Complete demonstration must fit, including final push")
        trace = json.loads(encoded)
        if trace["turns"][-1]["result"]["observation"]["result"] != "pushed" or not trace["solved"]:
            raise ValueError("Missing terminal push")
        env = RewardAdapter(r["board"], 40, RewardConfig(**baseline["rewards"]))
        messages = [Message("system", baseline["system_prompt"])]
        output_used = total_used = 0
        for e, turn in zip(made, trace["turns"], strict=True):
            board = env.game.observe().board
            score = oracle.score(board)
            if not score["complete"] or e.action not in score["good_actions"]:
                raise ValueError("Unverified optimal teacher action")
            messages.append(
                observation_message(
                    env, RolloutConfig(**baseline["rollout"]), output_used, total_used
                )
            )
            prompt = tokenizer.apply_chat_template(
                [asdict(m) for m in messages], tokenize=False, add_generation_prompt=True
            )
            if prompt != e.prompt:
                raise ValueError("Teacher history/template mismatch")
            states.append(
                {
                    "example_index": len(examples),
                    "origin": e.origin,
                    "turn": e.turn,
                    "board": board,
                    "board_sha256": board_hash(board),
                    "score": score,
                    "messages": [asdict(m) for m in messages],
                    "total_tokens_left": baseline["rollout"]["total_token_budget"] - total_used,
                }
            )
            examples.append(e)
            result = env.step(e.action)
            messages.extend(
                [
                    Message("assistant", turn["generation"]["text"]),
                    Message("user", f"Action result: {result.observation.result}."),
                ]
            )
            output_used += len(turn["generation"]["completion_ids"])
            total_used += len(turn["generation"]["prompt_ids"]) + len(
                turn["generation"]["completion_ids"]
            )
        traces.append(
            {
                "origin": r["board_sha256"],
                "family": r["family"],
                "split": "train",
                "trajectory": trace,
            }
        )
    path = ROOT / "examples.jsonl"
    path.write_text("".join(json.dumps(asdict(e), sort_keys=True) + "\n" for e in examples))
    write(
        path.with_suffix(".manifest.json"),
        {"examples": len(examples), "examples_sha256": digest(path)},
    )
    (ROOT / "states.jsonl").write_text(
        "".join(json.dumps(s, sort_keys=True) + "\n" for s in states)
    )
    (ROOT / "demonstrations.jsonl").write_text(
        "".join(json.dumps(t, sort_keys=True) + "\n" for t in traces)
    )
    actions = {a: tokenizer.encode(a, add_special_tokens=False) for a in "UDLR"}
    if any(len(v) != 1 for v in actions.values()):
        raise ValueError("Single-action token alignment changed")
    for e in examples:
        if e.input_ids[e.prompt_length :] != (actions[e.action][0], tokenizer.eos_token_id):
            raise ValueError("Labels must be action and intended EOS only")
    write(
        ROOT / "prepared.json",
        {
            "status": "PARTIAL",
            "source_sha256": source_fingerprints(),
            "config_sha256": digest(CONFIG),
            "levels": 8,
            "examples": len(examples),
            "terminal_examples": 8,
            "excluded": 0,
            "max_sequence": max(len(e.input_ids) for e in examples),
            "action_counts": dict(Counter(e.action for e in examples)),
            "action_token_ids": actions,
            "eos_token_id": tokenizer.eos_token_id,
            "files_sha256": {
                str(p): digest(p)
                for p in [
                    path,
                    path.with_suffix(".manifest.json"),
                    ROOT / "states.jsonl",
                    ROOT / "demonstrations.jsonl",
                ]
            },
            "validation_access": False,
            "test_access": False,
        },
    )
    print(json.dumps({"prepared_examples": len(examples), "terminal_pushes": 8}), flush=True)


def checked_data() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    c, b = config()
    p = json.loads((ROOT / "prepared.json").read_text())
    if p["source_sha256"] != source_fingerprints() or p["config_sha256"] != digest(CONFIG):
        raise ValueError("Prepared data source/config changed")
    if any(digest(Path(k)) != v for k, v in p["files_sha256"].items()):
        raise ValueError("Prepared data bytes changed")
    return c, b, p


def policy_at(adapter: Path, c: dict[str, Any], b: dict[str, Any], training: bool) -> HFPolicy:
    p = HFPolicy(verified_download(b)["snapshot"], c["seed"] if training else b["seed"])
    p.model = importlib.import_module("peft").PeftModel.from_pretrained(
        p.model, adapter, is_trainable=training
    )
    p.model.eval()
    return p


def evaluate(stage: str) -> None:
    c, b, prepared = checked_data()
    out = ROOT / stage
    if out.exists():
        raise ValueError("Never overwrite evaluation")
    adapter = Path(c["initial_sft"])
    if stage == "after":
        t = json.loads((ROOT / "train/summary.json").read_text())
        if t["status"] != "PARTIAL" or not t["reload"]["reload_state_exact"]:
            raise ValueError("No healthy diagnostic checkpoint")
        adapter = Path(c["checkpoint"])
        if digest(adapter / "adapter_model.safetensors") != t["reload"]["adapter_sha256"]:
            raise ValueError("Diagnostic checkpoint changed")
    out.mkdir()
    started = time.perf_counter()
    p = policy_at(adapter, c, b, False)
    p.model.requires_grad_(False)
    examples = load_examples(ROOT / "examples.jsonl")
    states = [json.loads(line) for line in (ROOT / "states.jsonl").read_text().splitlines()]
    oracle = Oracle()
    probes = []
    with (out / "probes.jsonl").open("x") as stream:
        for context in ("teacher_history", "fresh_reset"):
            for s in states:
                if time.perf_counter() - started > 550:
                    raise TimeoutError("Evaluation wall budget")
                if context == "teacher_history":
                    messages = [Message(**m) for m in s["messages"]]
                    total = s["total_tokens_left"]
                else:
                    env = RewardAdapter(s["board"], 40, RewardConfig(**b["rewards"]))
                    messages = [
                        Message("system", b["system_prompt"]),
                        observation_message(env, RolloutConfig(**b["rollout"]), 0, 0),
                    ]
                    total = b["rollout"]["total_token_budget"]
                g = p.generate(messages, GenerationLimits(4, 4096, total))
                if context == "teacher_history" and g.prompt != examples[s["example_index"]].prompt:
                    raise RuntimeError("Probe differs from taught input")
                probabilities = {}
                for action in "UDLR":
                    generation = Generation(
                        action,
                        g.prompt,
                        g.prompt_ids,
                        (prepared["action_token_ids"][action][0], prepared["eos_token_id"]),
                    )
                    with p.torch.no_grad():
                        logps, _ = token_statistics(p.model, generation, p.torch)
                    values = logps.cpu().tolist()
                    probabilities[action] = {
                        "action_logp": values[0],
                        "eos_given_action_logp": values[1],
                        "action_probability": math.exp(values[0]),
                        "action_eos_probability": math.exp(sum(values)),
                    }
                action = g.text.strip()
                row = {
                    "context": context,
                    "origin": s["origin"],
                    "turn": s["turn"],
                    "example_index": s["example_index"],
                    "board": s["board"],
                    "score": s["score"],
                    "generation": asdict(g),
                    "model_token_mask": list(g.model_token_mask),
                    "valid": action in "UDLR" and len(action) == 1,
                    "optimal": action in s["score"]["good_actions"],
                    "probabilities": probabilities,
                    "good_action_mass": sum(
                        probabilities[a]["action_probability"] for a in s["score"]["good_actions"]
                    ),
                }
                probes.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
    demos = [json.loads(line) for line in (ROOT / "demonstrations.jsonl").read_text().splitlines()]
    demo_boards = {s["board_sha256"] for s in states}
    demo_boards.update(
        board_hash(t["trajectory"]["turns"][-1]["result"]["observation"]["board"]) for t in demos
    )
    episodes, failures = [], []
    with (out / "episodes.jsonl").open("x") as stream:
        for record in json.loads(Path(c["selection"]).read_text())["levels"]:
            if time.perf_counter() - started > 550:
                raise TimeoutError("Evaluation wall budget")
            t = rollout(
                record["board"],
                p,
                RolloutConfig(**b["rollout"]),
                RewardConfig(**b["rewards"]),
                b["system_prompt"],
            )
            verify_trajectory(t.to_json())
            trace = json.loads(t.to_json())
            row = {"origin": record["board_sha256"], "split": "train", "trajectory": trace}
            episodes.append(row)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            if not t.solved:
                failures.append(
                    {"origin": record["board_sha256"], **failure_report(trace, oracle, demo_boards)}
                )
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "episodes": len(episodes),
                        "solves": sum(e["trajectory"]["solved"] for e in episodes),
                    }
                ),
                flush=True,
            )
    result = {
        "status": "PARTIAL",
        "stage": stage,
        "split": "train",
        "checkpoint": str(adapter),
        "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
        "source_sha256": source_fingerprints(),
        "config_sha256": digest(CONFIG),
        "generation_config": p.decode_config.to_dict(),
        "inference_settings": b,
        "probes": {
            ctx: {
                "correct": sum(r["optimal"] for r in probes if r["context"] == ctx),
                "count": sum(r["context"] == ctx for r in probes),
                "invalid": sum(not r["valid"] for r in probes if r["context"] == ctx),
                "mean_good_action_mass": sum(
                    r["good_action_mass"] for r in probes if r["context"] == ctx
                )
                / len(states),
            }
            for ctx in ("teacher_history", "fresh_reset")
        },
        "solved": sum(e["trajectory"]["solved"] for e in episodes),
        "episodes": 8,
        "failures": failures,
        "seconds": time.perf_counter() - started,
        "peak_vram_allocated_bytes": p.torch.cuda.max_memory_allocated(),
        "peak_vram_reserved_bytes": p.torch.cuda.max_memory_reserved(),
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "validation_access": False,
        "test_access": False,
    }
    checked_data()
    write(out / "summary.json", result)


def train() -> None:
    c, b, prepared = checked_data()
    before = json.loads((ROOT / "before/summary.json").read_text())
    if before["adapter_sha256"] != c["initial_sft_sha256"]:
        raise ValueError("Starting measurement is not accepted SFT")
    out = ROOT / "train"
    if out.exists() or Path(c["checkpoint"]).exists() or Path(c["checkpoint_steps"]).exists():
        raise ValueError("Never overwrite a pilot/checkpoint")
    out.mkdir()
    started = time.perf_counter()
    p = policy_at(Path(c["initial_sft"]), c, b, True)
    torch = p.torch
    p.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    p.model.enable_input_require_grads()
    p.model.train()
    params = [v for n, v in p.model.named_parameters() if v.requires_grad]
    if not params or any(
        "lora_" not in n or v.dtype != torch.float32
        for n, v in p.model.named_parameters()
        if v.requires_grad
    ):
        raise RuntimeError("Train only accepted fp32 LoRA")
    examples = load_examples(ROOT / "examples.jsonl")
    optimizer = torch.optim.AdamW(params, lr=c["learning_rate"], weight_decay=0)
    rng = random.Random(c["seed"])
    order = list(range(len(examples)))
    rng.shuffle(order)
    cursor = 0
    exposure: Counter[int] = Counter()
    summary = {
        "status": "WIP",
        "source_sha256": source_fingerprints(),
        "config_sha256": digest(CONFIG),
        "initial_adapter_sha256": c["initial_sft_sha256"],
        "initial_actor_sha256": parameter_hash(p.model, torch),
        "optimizer_steps": 0,
        "torch_version": torch.__version__,
        "peft_version": importlib.import_module("peft").__version__,
        "transformers_version": importlib.import_module("transformers").__version__,
        "gpu": torch.cuda.get_device_name(0),
        "model_revision": b["model_revision"],
        "examples_presented": 0,
        "supervised_tokens": 0,
        "input_tokens": 0,
        "last_healthy_checkpoint": None,
    }
    write(out / "summary.json", summary)

    def save_step(step: int, active_optimizer: Any) -> None:
        path = Path(c["checkpoint_steps"]) / f"step-{step:03d}"
        pending = path.with_name(path.name + ".pending")
        pending.mkdir(parents=True, exist_ok=False)
        p.model.save_pretrained(pending, safe_serialization=True, save_embedding_layers=False)
        torch.save(
            {
                "optimizer": active_optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "step": step,
                "exposure": dict(exposure),
            },
            pending / "training_state.pt",
        )
        write(
            pending / "manifest.json",
            {
                "step": step,
                "source_sha256": source_fingerprints(),
                "config_sha256": digest(CONFIG),
                "adapter_sha256": digest(pending / "adapter_model.safetensors"),
                "training_state_sha256": digest(pending / "training_state.pt"),
            },
        )
        pending.rename(path)
        summary["last_healthy_checkpoint"] = str(path)

    try:
        save_step(0, optimizer)
        reason = "max_updates"
        with (out / "steps.jsonl").open("x") as stream:
            for step in range(512):
                if time.perf_counter() - started >= 550:
                    reason = "training_loop_wall_budget"
                    break
                if summary["source_sha256"] != source_fingerprints():
                    raise RuntimeError("Source drift")
                checked_data()
                tick = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                losses = []
                indices = []
                for _ in range(4):
                    if cursor == len(order):
                        rng.shuffle(order)
                        cursor = 0
                    index = order[cursor]
                    cursor += 1
                    indices.append(index)
                    loss = action_loss(p.model, examples[index], torch)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError("Nonfinite loss")
                    losses.append(loss.item())
                    (loss / 4).backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                if norm.item() == 0:
                    summary["unapplied_batch"] = {"indices": indices, "losses": losses}
                    reason = "zero_gradient_no_update"
                    break
                optimizer.step()
                torch.cuda.synchronize()
                if any(not torch.isfinite(v).all().item() for v in params):
                    raise RuntimeError("Nonfinite adapter")
                exposure.update(indices)
                record = {
                    "step": step + 1,
                    "indices": indices,
                    "loss": sum(losses) / 4,
                    "gradient_norm": norm.item(),
                    "seconds": time.perf_counter() - tick,
                    "sequence_lengths": [len(examples[i].input_ids) for i in indices],
                }
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                summary.update(
                    optimizer_steps=step + 1,
                    last_loss=record["loss"],
                    examples_presented=4 * (step + 1),
                    supervised_tokens=8 * (step + 1),
                    input_tokens=summary["input_tokens"]
                    + sum(len(examples[i].input_ids) - 1 for i in indices),
                    peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_vram_reserved_bytes=torch.cuda.max_memory_reserved(),
                    peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    run_seconds=time.perf_counter() - started,
                )
                if (step + 1) % 64 == 0:
                    save_step(step + 1, optimizer)
                write(out / "summary.json", summary)
                if (step + 1) % 16 == 0:
                    print(json.dumps({"step": step + 1, "loss": record["loss"]}), flush=True)
        if summary["optimizer_steps"] % 64:
            save_step(summary["optimizer_steps"], optimizer)
        del optimizer
        gc.collect()
        summary["reload"] = save_and_verify(
            p.model, torch, importlib.import_module("peft"), Path(c["checkpoint"]), examples[0], c
        )
        summary.update(
            status="PARTIAL",
            stopping_reason=reason,
            run_seconds=time.perf_counter() - started,
            exposure={str(i): exposure[i] for i in range(len(examples))},
        )
        checked_data()
        write(out / "summary.json", summary)
    except BaseException as error:
        summary.update(
            status="BLOCKED", error=repr(error), run_seconds=time.perf_counter() - started
        )
        write(out / "summary.json", summary)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "before", "train", "after"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        train()
    else:
        evaluate(args.stage)


if __name__ == "__main__":
    main()
