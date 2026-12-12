"""One-update train-only GRPO memory probe; not a full trainer or evaluation."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import resource
import time
from pathlib import Path
from typing import Any

from .hf_policy import HFPolicy
from .model_baseline import digest, source_fingerprints
from .policies import Generation
from .reward import RewardConfig
from .rollout import RolloutConfig, rollout, verify_trajectory
from .sft_data import train_records


def advantages(rewards: list[float]) -> list[float] | None:
    if len(rewards) != 2 or any(not math.isfinite(r) for r in rewards):
        raise ValueError("Probe requires two finite same-level returns")
    mean = sum(rewards) / 2
    variance = sum((r - mean) ** 2 for r in rewards) / 2
    if variance <= 1e-12:
        return None
    return [(r - mean) / math.sqrt(variance) for r in rewards]


def token_logps(model: Any, generation: Generation, torch: Any) -> Any:
    targets = generation.completion_ids
    if not targets or not generation.prompt_ids:
        raise ValueError("Need prompt and generated tokens to optimize")
    context = (generation.prompt_ids + targets)[:-1]
    device = next(model.parameters()).device
    ids = torch.tensor([context], device=device, dtype=torch.long)
    labels = torch.tensor(targets, device=device, dtype=torch.long)
    logits = (
        model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=len(targets),
        )
        .logits[0]
        .float()
    )
    values = logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
    if not torch.isfinite(values).all().item():
        raise RuntimeError("Nonfinite GRPO log probabilities")
    return values


def surrogate(
    current: Any,
    old: Any,
    reference: Any,
    advantage: float,
    torch: Any,
    epsilon: float = 0.2,
    beta: float = 0.01,
) -> Any:
    ratio = (current - old).exp()
    policy = -torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
    delta = reference - current
    kl = delta.exp() - delta - 1
    return policy + beta * kl


def validate_sft_gate(
    validation: dict[str, Any],
    pilot: dict[str, Any],
    adapter_hash: str,
    sft_config_hash: str,
    baseline_hash: str,
    episodes_hash: str,
) -> None:
    """Protocol evidence must describe the exact completed pilot being optimized."""
    rate = validation.get("protocol_valid_rate", 0)
    if (
        validation.get("status") != "PARTIAL"
        or validation.get("completed") != 40
        or validation.get("split") != "validation"
        or validation.get("test_access") is not False
        or not math.isfinite(rate)
        or not 0.95 <= rate <= 1.0
        or validation.get("adapter_sha256") != adapter_hash
        or validation.get("sft_config_sha256") != sft_config_hash
        or validation.get("baseline_config_sha256") != baseline_hash
        or validation.get("episodes_sha256") != episodes_hash
        or pilot.get("status") != "PARTIAL"
        or pilot.get("optimizer_steps") != 128
        or pilot.get("config_sha256") != sft_config_hash
        or pilot.get("reload", {}).get("adapter_sha256") != adapter_hash
        or not pilot.get("reload", {}).get("reload_state_exact")
    ):
        raise ValueError("SFT protocol/checkpoint gate failed; no GRPO spending")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="At most one short same-level GRPO optimizer update"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite or automatically retry a fit probe")
    cfg = json.loads(args.config.read_text())
    validation = json.loads(Path("results/sft-v1/validation-sft/summary.json").read_text())
    sft_cfg = json.loads(Path(cfg["sft_config"]).read_text())
    baseline = json.loads(Path(sft_cfg["baseline_config"]).read_text())
    pilot = json.loads(Path("results/sft-v1/pilot/summary.json").read_text())
    adapter = Path(pilot["checkpoint"])
    adapter_hash = digest(adapter / "adapter_model.safetensors")
    if adapter_hash != pilot["reload"]["adapter_sha256"]:
        raise ValueError("SFT checkpoint changed")
    validate_sft_gate(
        validation,
        pilot,
        adapter_hash,
        digest(Path(cfg["sft_config"])),
        digest(Path(sft_cfg["baseline_config"])),
        digest(Path("results/sft-v1/validation-sft/episodes.jsonl")),
    )
    if any(digest(Path(p)) != h for p, h in pilot["source_sha256"].items()):
        raise ValueError("Trained SFT runtime source changed")
    records = train_records(Path(sft_cfg["corpus"]))[:3]
    args.output.mkdir(parents=True)
    report: dict[str, Any] = {
        "status": "WIP",
        "purpose": "one-update memory fit only",
        "optimizer_steps": 0,
        "config_sha256": digest(args.config),
        "source_sha256": source_fingerprints(),
        "sft_adapter_sha256": adapter_hash,
        "reference": "fixed initial SFT cached logps; valid for this single update only",
        "zero_variance_groups": 0,
        "groups": [],
    }

    def write() -> None:
        (args.output / "summary.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )

    write()
    started = time.perf_counter()
    try:
        download = json.loads(Path(baseline["model_download_receipt"]).read_text())
        policy = HFPolicy(download["snapshot"], cfg["seed"])
        torch = policy.torch
        peft = importlib.import_module("peft")
        policy.model = peft.PeftModel.from_pretrained(policy.model, adapter, is_trainable=True)
        policy.model.eval()
        # Full-softmax sampling at temperature1 matches cached raw log-probabilities.
        policy.decode_config.do_sample = True
        policy.decode_config.temperature = 1.0
        policy.decode_config.top_k = 0
        policy.decode_config.top_p = 1.0
        report["sampling"] = policy.decode_config.to_dict()
        trainable = [(n, p) for n, p in policy.model.named_parameters() if p.requires_grad]
        params = [p for _, p in trainable]
        if (
            not params
            or any("lora_" not in n or p.dtype != torch.float32 for n, p in trainable)
            or sum(p.numel() for p in params) != pilot["trainable_parameters"]
        ):
            raise ValueError("Unexpected GRPO trainable parameters")
        rc = RolloutConfig(**cfg["rollout"])
        for record in records:
            if time.perf_counter() - started > cfg["max_run_seconds"]:
                raise RuntimeError("GRPO fit wall cap")
            tick = time.perf_counter()
            group = [
                rollout(
                    record["board"],
                    policy,
                    rc,
                    RewardConfig(**baseline["rewards"]),
                    baseline["system_prompt"],
                )
                for _ in range(2)
            ]
            for t in group:
                verify_trajectory(t.to_json())
            rewards = [t.total_reward for t in group]
            adv = advantages(rewards)
            with (args.output / "groups.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "origin": record["board_sha256"],
                            "split": "train",
                            "family": record["family"],
                            "trajectories": [json.loads(t.to_json()) for t in group],
                            "rewards": rewards,
                            "advantages": adv,
                        }
                    )
                    + "\n"
                )
            report["groups"].append(
                {
                    "origin": record["board_sha256"],
                    "rewards": rewards,
                    "advantages": adv,
                    "rollout_seconds": time.perf_counter() - tick,
                }
            )
            if adv is None:
                report["zero_variance_groups"] += 1
                write()
                continue
            if any(not t.turns for t in group):
                raise RuntimeError("Empty group member")
            # Both old and reference are the exact initial SFT policy, cached before any update.
            with torch.no_grad():
                cached = [
                    [
                        token_logps(policy.model, turn.generation, torch).detach().cpu().clone()
                        for turn in t.turns
                    ]
                    for t in group
                ]
            policy.model.config.use_cache = False
            policy.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            policy.model.enable_input_require_grads()
            policy.model.train()
            optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0)
            optimizer.zero_grad(set_to_none=True)
            before = [p.detach().cpu().clone() for p in params]
            torch.cuda.synchronize()
            tick = time.perf_counter()
            loss_sum = 0.0
            sampled_kl = 0.0
            sampled_negative_logp = 0.0
            model_tokens = 0
            for i, t in enumerate(group):
                length = sum(len(turn.generation.completion_ids) for turn in t.turns)
                for j, turn in enumerate(t.turns):
                    if time.perf_counter() - started > cfg["max_run_seconds"]:
                        raise RuntimeError("GRPO fit wall cap")
                    current = token_logps(policy.model, turn.generation, torch)
                    old = cached[i][j].to(current.device)
                    term = surrogate(current, old, old, adv[i], torch).sum() / (2 * length)
                    if not torch.isfinite(term).item():
                        raise RuntimeError("Nonfinite GRPO objective")
                    old_values = old.detach().cpu().tolist()
                    current_values = current.detach().cpu().tolist()
                    sampled_kl += sum(
                        math.exp(o - c) - (o - c) - 1
                        for o, c in zip(old_values, current_values, strict=True)
                    ) / (2 * length)
                    sampled_negative_logp -= sum(current_values) / (2 * length)
                    with (args.output / "loss-terms.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps(
                                {
                                    "origin": record["board_sha256"],
                                    "trajectory": i,
                                    "turn": j,
                                    "generated_ids": turn.generation.completion_ids,
                                    "current_logps": current_values,
                                    "old_logps": old_values,
                                    "reference_logps": old_values,
                                    "advantage": adv[i],
                                    "trajectory_tokens": length,
                                    "loss": term.item(),
                                }
                            ) + "\n"
                        )
                    loss_sum += term.item()
                    term.backward()
                    model_tokens += len(current)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if norm.item() == 0:
                raise RuntimeError("Zero GRPO gradient")
            optimizer.step()
            torch.cuda.synchronize()
            if any(not torch.isfinite(p).all().item() for p in params):
                raise RuntimeError("Nonfinite GRPO parameters")
            changed = any(
                not torch.equal(p.detach().cpu(), b) for p, b in zip(params, before, strict=True)
            )
            if not changed:
                raise RuntimeError("GRPO optimizer made no change")
            report.update(
                {
                    "optimizer_steps": 1,
                    "gradient_norm": norm.item(),
                    "objective": loss_sum,
                    "sampled_kl_mean_per_trajectory": sampled_kl,
                    "sampled_negative_logp_mean_per_trajectory": sampled_negative_logp,
                    "optimized_model_tokens": model_tokens,
                    "optimizer_seconds": time.perf_counter() - tick,
                    "adapter_updated_in_memory": True,
                }
            )
            break
        report.update(
            {
                "status": "PARTIAL" if report["optimizer_steps"] == 1 else "SKIPPED_ZERO_VARIANCE",
                "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "run_seconds": time.perf_counter() - started,
                "limits": "one serialized update; cached initial-SFT reference; not TRL",
            }
        )
        if digest(adapter / "adapter_model.safetensors") != adapter_hash:
            raise RuntimeError("SFT adapter artifact mutated")
        write()
        print(json.dumps(report), flush=True)
    except BaseException as error:
        report.update({"status": "BLOCKED", "failure": f"{type(error).__name__}: {error}"})
        write()
        raise


if __name__ == "__main__":
    main()
