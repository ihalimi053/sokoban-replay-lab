"""Bounded adapter-only optimizer pilot. No evaluator/prompt/test-set changes."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import random
import resource
import time
from math import isfinite
from pathlib import Path
from typing import Any

from .hf_policy import HFPolicy
from .model_baseline import digest, source_fingerprints
from .sft_data import SFTExample, causal_parts, load_examples


def action_loss(model: Any, example: SFTExample, torch: Any) -> Any:
    context, target = causal_parts(example)
    device = next(model.parameters()).device
    ids = torch.tensor([context], dtype=torch.long, device=device)
    targets = torch.tensor([target], dtype=torch.long, device=device)
    # Input excludes the final EOS. Last N hidden positions predict the N labels.
    logits = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=len(target),
    ).logits
    return torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
    )


def load_training_model(config: dict[str, Any]) -> tuple[Any, Any, Any]:
    baseline = json.loads(Path(config["baseline_config"]).read_text())
    download = json.loads(Path(baseline["model_download_receipt"]).read_text())
    for name, info in download["files"].items():
        if digest(Path(download["snapshot"]) / name) != info["sha256"]:
            raise ValueError("Base checkpoint changed")
    policy = HFPolicy(download["snapshot"], config["seed"])
    peft = importlib.import_module("peft")
    model = peft.get_peft_model(policy.model, peft.LoraConfig(**config["lora"]))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not parameters or any(
        "lora_" not in n or p.dtype != policy.torch.float32 for n, p in parameters
    ):
        raise RuntimeError("Only fp32 LoRA parameters may be trainable")
    return model, policy.torch, peft


def save_and_verify(
    model: Any, torch: Any, peft: Any, output: Path, example: SFTExample, config: dict[str, Any]
) -> dict[str, Any]:
    if output.exists():
        raise ValueError("Never overwrite a checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.inference_mode():
        expected_loss = action_loss(model, example, torch).item()
    expected = {
        k: v.detach().cpu().clone() for k, v in peft.get_peft_model_state_dict(model).items()
    }
    model.save_pretrained(output, safe_serialization=True, save_embedding_layers=False)
    # Reload into the same frozen base after removing adapters. No second GPU base copy.
    base = model.unload()
    reloaded = peft.PeftModel.from_pretrained(base, output, is_trainable=False)
    reloaded.eval()
    actual = peft.get_peft_model_state_dict(reloaded)
    if set(actual) != set(expected) or any(
        not torch.equal(v.detach().cpu(), expected[k]) for k, v in actual.items()
    ):
        raise RuntimeError("Adapter state reload mismatch")
    with torch.inference_mode():
        actual_loss = action_loss(reloaded, example, torch).item()
    if (
        not isfinite(expected_loss)
        or not isfinite(actual_loss)
        or abs(actual_loss - expected_loss) > 0.01
    ):
        raise RuntimeError("Reloaded adapter output mismatch")
    return {
        "saved_loss": expected_loss,
        "reloaded_loss": actual_loss,
        "tensor_count": len(expected),
        "adapter_sha256": digest(output / "adapter_model.safetensors"),
        "adapter_config_sha256": digest(output / "adapter_config.json"),
        "reload_state_exact": True,
        "reload_method": "unload/reinject same frozen base; validation loads fresh process",
    }


def validate_probe(
    probe: dict[str, Any], config_hash: str, examples_hash: str, sources: dict[str, str]
) -> None:
    """A fit gate is valid only for the source/config/data actually measured."""
    if (
        probe.get("status") != "PARTIAL"
        or probe.get("optimizer_steps") != 1
        or not probe.get("reload", {}).get("reload_state_exact")
        or probe.get("config_sha256") != config_hash
        or probe.get("examples_sha256") != examples_hash
        or probe.get("source_sha256") != sources
    ):
        raise ValueError("Real optimizer/reload gate missing or source/config/data changed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["probe", "pilot"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.checkpoint.exists():
        parser.error("Never overwrite training evidence/checkpoints")
    cfg = json.loads(args.config.read_text())
    if (
        cfg["no_test"] is not True
        or digest(Path(cfg["baseline_config"])) != cfg["baseline_config_sha256"]
    ):
        raise ValueError("Fixed inference contract changed")
    examples_path = Path(cfg["examples"])
    examples = load_examples(examples_path)
    if any(len(e.input_ids) > cfg["sequence_cap"] for e in examples):
        raise ValueError("Example exceeds measured sequence cap")
    if args.mode == "pilot":
        probe = json.loads(Path("results/sft-v1/probe/summary.json").read_text())
        validate_probe(probe, digest(args.config), digest(examples_path), source_fingerprints())
    args.output.mkdir(parents=True)
    summary: dict[str, Any] = {
        "status": "WIP",
        "mode": args.mode,
        "config_sha256": digest(args.config),
        "examples_sha256": digest(examples_path),
        "source_sha256": source_fingerprints(),
        "checkpoint": str(args.checkpoint),
        "optimizer_steps": 0,
        "seed": cfg["seed"],
        "command": __import__("sys").argv,
    }
    summary_path = args.output / "summary.json"

    def write() -> None:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    write()
    started = time.perf_counter()
    try:
        model, torch, peft = load_training_model(cfg)
        params = [p for p in model.parameters() if p.requires_grad]
        summary["trainable_parameters"] = sum(p.numel() for p in params)
        summary["load_seconds"] = time.perf_counter() - started
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["torch_version"] = torch.__version__
        optimizer = torch.optim.AdamW(
            params,
            lr=cfg["optimizer"]["learning_rate"],
            weight_decay=cfg["optimizer"]["weight_decay"],
        )
        rng = random.Random(cfg["seed"])
        order = list(range(len(examples)))
        rng.shuffle(order)
        if args.mode == "probe":
            order = [max(range(len(examples)), key=lambda i: len(examples[i].input_ids))]
        steps = 1 if args.mode == "probe" else cfg["optimizer_steps"]
        accumulation = 1 if args.mode == "probe" else cfg["gradient_accumulation"]
        before = [p.detach().cpu().clone() for p in params] if args.mode == "probe" else []
        records = []
        cursor = 0
        for step in range(steps):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            indices = []
            for _ in range(accumulation):
                if time.perf_counter() - started >= cfg["max_run_seconds"]:
                    raise RuntimeError("Training wall-time budget exhausted")
                if cursor == len(order):
                    rng.shuffle(order)
                    cursor = 0
                index = order[cursor]
                cursor += 1
                indices.append(index)
                loss = action_loss(model, examples[index], torch)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Nonfinite training loss")
                losses.append(loss.item())
                (loss / accumulation).backward()
            norm = torch.nn.utils.clip_grad_norm_(
                params, cfg["optimizer"]["max_grad_norm"], error_if_nonfinite=True
            )
            if not any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in params):
                raise RuntimeError("No nonzero adapter gradient")
            optimizer.step()
            torch.cuda.synchronize()
            if any(not torch.isfinite(p).all().item() for p in params):
                raise RuntimeError("Nonfinite adapter parameters")
            record = {
                "optimizer_step": step + 1,
                "example_indices": indices,
                "loss": sum(losses) / len(losses),
                "gradient_norm": norm.item(),
                "seconds": time.perf_counter() - tick,
                "sequence_lengths": [len(examples[i].input_ids) for i in indices],
            }
            records.append(record)
            with (args.output / "steps.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            summary.update(
                {
                    "optimizer_steps": step + 1,
                    "last_loss": record["loss"],
                    "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "run_seconds": time.perf_counter() - started,
                }
            )
            write()
            print(json.dumps({"mode": args.mode, **record}), flush=True)
        if before and not any(
            not torch.equal(p.detach().cpu(), b) for p, b in zip(params, before, strict=True)
        ):
            raise RuntimeError("Optimizer did not update the adapter")
        del optimizer
        gc.collect()
        summary["reload"] = save_and_verify(
            model, torch, peft, args.checkpoint, examples[order[0]], cfg
        )
        summary.update(
            {
                "status": "PARTIAL",
                "run_seconds": time.perf_counter() - started,
                "mean_step_seconds": sum(r["seconds"] for r in records) / len(records),
                "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
        write()
    except BaseException as error:
        summary.update(
            {
                "status": "BLOCKED",
                "failure": f"{type(error).__name__}: {error}",
                "run_seconds": time.perf_counter() - started,
            }
        )
        write()
        raise


if __name__ == "__main__":
    main()
