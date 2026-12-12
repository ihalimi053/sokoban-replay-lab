"""One bounded GRPO pilot with a separate immutable SFT reference and resumable state."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import random
import resource
import time
from pathlib import Path
from typing import Any

from .grpo_fit import advantages, surrogate
from .grpo_reference import FrozenReference, parameter_hash, tensor_tree_hash, token_statistics
from .hf_policy import HFPolicy
from .model_baseline import digest, source_fingerprints
from .policies import Generation, GenerationLimits, Message
from .reward import RewardAdapter, RewardConfig
from .rollout import RolloutConfig, observation_message, rollout, verify_trajectory
from .sft_data import train_records


def validate_config(c: dict[str, Any]) -> None:
    for name, bound in [
        ("max_updates", 20),
        ("max_seconds", 600),
        ("max_groups", 40),
        ("max_rollouts", 80),
    ]:
        if type(c[name]) is not int or not 1 <= c[name] <= bound:
            raise ValueError(f"Invalid bound: {name}")
    profile = c.get("profile", "pilot-h8-v1")
    if profile not in ("pilot-h8-v1", "repeatability-h12-v1"):
        raise ValueError("Unknown bounded profile")
    horizon, context = (12, 1536) if profile == "repeatability-h12-v1" else (8, 1024)
    if (
        c["group_size"] != 2
        or c["rollout"] != {
            "action_budget": horizon, "max_prompt_tokens": context, "max_new_tokens": 4,
            "output_token_budget": horizon * 4, "total_token_budget": 10000,
        }
        or c["max_rollouts"] < 2
        or type(c["max_consecutive_zero_variance"]) is not int
        or not 1 <= c["max_consecutive_zero_variance"] <= 5
        or c["train_max_solution_length"] != 8
        or c["resume_after_update"] != 2
        or c["checkpoint_every"] != 1
        or c["learning_rate"] != 2e-5
        or c["clip_epsilon"] != 0.2
        or c["kl_beta"] != 0.01
    ):
        raise ValueError("Pilot scope changed")


def validate_resume_state(state: dict[str, Any], cfg: dict[str, Any]) -> None:
    limits = {
        "updates": cfg["max_updates"],
        "groups": cfg["max_groups"],
        "rollouts": cfg["max_rollouts"],
        "zero_variance": cfg["max_groups"],
        "consecutive_zero": cfg["max_groups"],
        "cursor": cfg["max_groups"],
    }
    for key, limit in limits.items():
        if type(state[key]) is not int or not 0 <= state[key] <= limit:
            raise ValueError("Invalid resumed budget counter")
    if (
        state["rollouts"] != 2 * state["groups"]
        or state["cursor"] != state["groups"]
        or state["updates"] + state["zero_variance"] != state["groups"]
        or state["consecutive_zero"] > state["zero_variance"]
        or type(state["resumed"]) is not bool
    ):
        raise ValueError("Resumed counters disagree")


def validate_inputs(cfg: dict[str, Any]) -> None:
    if digest(Path(cfg["baseline_config"])) != cfg["baseline_config_sha256"]:
        raise RuntimeError("Fixed inference/reward config changed")
    if digest(Path("data/generated/cpu-v1/levels.jsonl")) != cfg["corpus_sha256"]:
        raise RuntimeError("Frozen corpus changed")
    if (
        digest(Path(cfg["initial_sft"]) / "adapter_config.json")
        != cfg["initial_adapter_config_sha256"]
    ):
        raise RuntimeError("Initial adapter config changed")
    if digest(Path(cfg["initial_sft"]) / "adapter_model.safetensors") != cfg["initial_sft_sha256"]:
        raise RuntimeError("Initial SFT checkpoint changed")
    preserved = Path("results/grpo-pilot-v1/preserved-source.json")
    if digest(preserved) != cfg["preserved_source_sha256"]:
        raise RuntimeError("Preserved source receipt changed")
    for name, expected in json.loads(preserved.read_text()).items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f"Preserved evaluator/source changed: {name}")


def verified_download(baseline: dict[str, Any]) -> dict[str, Any]:
    receipt = Path(baseline["model_download_receipt"])
    if digest(receipt) != baseline["model_download_sha256"]:
        raise RuntimeError("Model download receipt changed")
    download: dict[str, Any] = json.loads(receipt.read_text())
    if download["revision"] != baseline["model_revision"]:
        raise RuntimeError("Base model revision changed")
    for name, info in download["files"].items():
        path = Path(download["snapshot"]) / name
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        if path.stat().st_size != info["bytes"] or hasher.hexdigest() != info["sha256"]:
            raise RuntimeError(f"Base model file changed: {name}")
    return download


class BudgetPolicy:
    def __init__(self, policy: HFPolicy, deadline: float) -> None:
        self.policy, self.deadline = policy, deadline

    def generate(self, messages: Any, limits: GenerationLimits) -> Generation:
        if time.perf_counter() >= self.deadline:
            raise TimeoutError("wall_budget")
        return self.policy.generate(messages, limits)


def anchor_generation(
    tokenizer: Any, record: dict[str, Any], baseline: dict[str, Any], rc: RolloutConfig
) -> Generation:
    env = RewardAdapter(record["board"], rc.action_budget, RewardConfig(**baseline["rewards"]))
    messages = [Message("system", baseline["system_prompt"]), observation_message(env, rc, 0, 0)]
    prompt = tokenizer.apply_chat_template(
        [{"role": m.role, "content": m.content} for m in messages],
        tokenize=False,
        add_generation_prompt=True,
    )
    return Generation(
        "R",
        prompt,
        tuple(tokenizer.encode(prompt, add_special_tokens=False)),
        tuple(tokenizer.encode("R", add_special_tokens=False)) + (tokenizer.eos_token_id,),
    )


class Bundle:
    def __init__(
        self,
        cfg: dict[str, Any],
        baseline: dict[str, Any],
        record: dict[str, Any],
        policy_path: Path | None = None,
    ) -> None:
        peft = importlib.import_module("peft")
        download = verified_download(baseline)
        initial = Path(cfg["initial_sft"])
        if digest(initial / "adapter_model.safetensors") != cfg["initial_sft_sha256"]:
            raise RuntimeError("Initial SFT checkpoint changed")
        self.policy = HFPolicy(download["snapshot"], cfg["seed"])
        self.torch = self.policy.torch
        self.policy.model = peft.PeftModel.from_pretrained(
            self.policy.model, policy_path or initial, is_trainable=True
        )
        self.policy.decode_config.do_sample = True
        self.policy.decode_config.temperature = 1.0
        self.policy.decode_config.top_k = 0
        self.policy.decode_config.top_p = 1.0
        self.params = [p for p in self.policy.model.parameters() if p.requires_grad]
        if not self.params or any(
            "lora_" not in n or p.dtype != self.torch.float32
            for n, p in self.policy.model.named_parameters()
            if p.requires_grad
        ):
            raise RuntimeError("Actor must train only fp32 LoRA")
        reference_policy = HFPolicy(download["snapshot"], cfg["seed"])
        reference_policy.model = peft.PeftModel.from_pretrained(
            reference_policy.model, initial, is_trainable=False
        )
        reference_policy.model.eval()
        reference_policy.model.requires_grad_(False)
        anchor = anchor_generation(
            self.policy.tokenizer, record, baseline, RolloutConfig(**cfg["rollout"])
        )
        self.reference = FrozenReference(
            reference_policy.model, self.torch, cfg["initial_sft_sha256"], anchor
        )
        self.optimizer = self.torch.optim.AdamW(
            self.params, lr=cfg["learning_rate"], weight_decay=0
        )
        self.policy.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.policy.model.enable_input_require_grads()
        self.reference.check(self.policy.model, self.optimizer)


def save_checkpoint(
    bundle: Bundle, path: Path, state: dict[str, Any], config_hash: str, sources: dict[str, str]
) -> dict[str, Any]:
    if path.exists():
        raise ValueError("Never overwrite a GRPO checkpoint")
    pending = path.with_name(path.name + ".pending")
    pending.mkdir(parents=True, exist_ok=False)
    bundle.policy.model.save_pretrained(
        pending, safe_serialization=True, save_embedding_layers=False
    )
    torch = bundle.torch
    payload = {
        "actor_sha256": parameter_hash(bundle.policy.model, torch),
        "optimizer": bundle.optimizer.state_dict(),
        "optimizer_sha256": tensor_tree_hash(bundle.optimizer.state_dict(), torch),
        "state": state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "reference": bundle.reference.identity(),
        "config_sha256": config_hash,
        "source_sha256": sources,
    }
    torch.save(payload, pending / "training_state.pt")
    meta = {
        "adapter_sha256": digest(pending / "adapter_model.safetensors"),
        "adapter_config_sha256": digest(pending / "adapter_config.json"),
        "actor_sha256": payload["actor_sha256"],
        "training_state_sha256": digest(pending / "training_state.pt"),
        "reference": bundle.reference.identity(),
        "state": state,
        "config_sha256": config_hash,
        "source_sha256": sources,
    }
    (pending / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    pending.rename(path)
    return meta


def restore_checkpoint(
    bundle: Bundle, path: Path, config_hash: str, sources: dict[str, str]
) -> dict[str, Any]:
    meta = json.loads((path / "manifest.json").read_text())
    if (
        meta["config_sha256"] != config_hash
        or meta["source_sha256"] != sources
        or digest(path / "adapter_model.safetensors") != meta["adapter_sha256"]
        or digest(path / "adapter_config.json") != meta["adapter_config_sha256"]
        or digest(path / "training_state.pt") != meta["training_state_sha256"]
    ):
        raise RuntimeError("Checkpoint provenance mismatch")
    payload = bundle.torch.load(path / "training_state.pt", map_location="cpu", weights_only=True)
    for key in ("state", "reference", "config_sha256", "source_sha256", "actor_sha256"):
        if payload[key] != meta[key]:
            raise RuntimeError("Checkpoint payload/manifest mismatch")
    if parameter_hash(bundle.policy.model, bundle.torch) != payload["actor_sha256"]:
        raise RuntimeError("Actor resume mismatch")
    bundle.reference.compare_identity(payload["reference"])
    bundle.optimizer.load_state_dict(payload["optimizer"])
    if tensor_tree_hash(bundle.optimizer.state_dict(), bundle.torch) != payload["optimizer_sha256"]:
        raise RuntimeError("Optimizer resume mismatch")
    bundle.torch.set_rng_state(payload["torch_rng"])
    bundle.torch.cuda.set_rng_state_all(payload["cuda_rng"])
    bundle.reference.check(bundle.policy.model, bundle.optimizer)
    return dict(payload["state"])


def update_group(
    bundle: Bundle,
    group: Any,
    adv: list[float],
    cfg: dict[str, Any],
    deadline: float,
    stream: Any,
    group_index: int,
    cached: tuple[Any, Any],
) -> dict[str, Any]:
    torch = bundle.torch
    model = bundle.policy.model
    model.eval()
    old, reference = cached
    model.train()
    bundle.optimizer.zero_grad(set_to_none=True)
    before = [p.detach().cpu().clone() for p in bundle.params]
    loss_sum = kl_sum = entropy_sum = 0.0
    tokens = 0
    torch.cuda.synchronize()
    started = time.perf_counter()
    for i, trajectory in enumerate(group):
        length = sum(len(t.generation.completion_ids) for t in trajectory.turns)
        if length == 0:
            raise RuntimeError("Empty optimizer trajectory")
        for j, turn in enumerate(trajectory.turns):
            if time.perf_counter() >= deadline:
                raise TimeoutError("wall_budget_during_update")
            current, entropy = token_statistics(model, turn.generation, torch)
            previous = old[i][j].to(current.device)
            ref = reference[i][j].to(current.device)
            term = surrogate(
                current, previous, ref, adv[i], torch, cfg["clip_epsilon"], cfg["kl_beta"]
            ).sum() / (2 * length)
            if not torch.isfinite(term).item():
                raise RuntimeError("Nonfinite GRPO objective")
            delta = (ref - current).detach()
            kl = float((delta.expm1() - delta).sum().item()) / (2 * length)
            ent = float(entropy.sum().item()) / (2 * length)
            values = {
                "group": group_index,
                "trajectory": i,
                "turn": j,
                "generated_ids": turn.generation.completion_ids,
                "current_logps": current.detach().cpu().tolist(),
                "old_logps": previous.cpu().tolist(),
                "reference_logps": ref.cpu().tolist(),
                "categorical_entropies": entropy.cpu().tolist(),
                "advantage": adv[i],
                "trajectory_tokens": length,
                "loss": term.item(),
                "weighted_kl": kl,
                "weighted_entropy": ent,
            }
            stream.write(json.dumps(values) + "\n")
            stream.flush()
            loss_sum += term.item()
            kl_sum += kl
            entropy_sum += ent
            tokens += len(current)
            term.backward()
    norm = torch.nn.utils.clip_grad_norm_(bundle.params, 1.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("Zero gradient on nonzero-variance group")
    bundle.optimizer.step()
    torch.cuda.synchronize()
    if any(not torch.isfinite(p).all().item() for p in bundle.params):
        raise RuntimeError("Nonfinite actor")
    if not any(
        not torch.equal(p.detach().cpu(), b) for p, b in zip(bundle.params, before, strict=True)
    ):
        raise RuntimeError("Optimizer made no change")
    return {
        "objective": loss_sum,
        "sampled_kl": kl_sum,
        "categorical_entropy": entropy_sum,
        "gradient_norm": norm.item(),
        "generated_tokens_optimized": tokens,
        "optimizer_seconds": time.perf_counter() - started,
    }


def cache_group(
    bundle: Bundle, group: Any, stream: Any, group_index: int
) -> tuple[Any, Any, dict[str, float]]:
    torch = bundle.torch
    old, reference = [], []
    kl_total = entropy_total = 0.0
    with torch.no_grad():
        for i, trajectory in enumerate(group):
            old_row, ref_row = [], []
            length = sum(len(t.generation.completion_ids) for t in trajectory.turns)
            if not length:
                raise RuntimeError("Empty sampled trajectory")
            for j, turn in enumerate(trajectory.turns):
                logp, entropy = token_statistics(bundle.policy.model, turn.generation, torch)
                ref, _ = token_statistics(bundle.reference.model, turn.generation, torch)
                old_row.append(logp.detach().cpu().clone())
                ref_row.append(ref.detach().cpu().clone())
                delta = ref - logp
                kl = (delta.expm1() - delta).sum().item() / (2 * length)
                ent = entropy.sum().item() / (2 * length)
                if not math.isfinite(kl) or not math.isfinite(ent):
                    raise RuntimeError("Nonfinite sampled KL/entropy")
                kl_total += kl
                entropy_total += ent
                stream.write(
                    json.dumps(
                        {
                            "group": group_index,
                            "trajectory": i,
                            "turn": j,
                            "generated_ids": turn.generation.completion_ids,
                            "old_logps": logp.cpu().tolist(),
                            "reference_logps": ref.cpu().tolist(),
                            "categorical_entropies": entropy.cpu().tolist(),
                            "trajectory_tokens": length,
                        }
                    )
                    + "\n"
                )
                stream.flush()
            old.append(old_row)
            reference.append(ref_row)
    return old, reference, {"sampled_kl": kl_total, "categorical_entropy": entropy_total}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    validate_inputs(cfg)
    if args.output.exists() or args.checkpoint_root.exists():
        raise ValueError("Never overwrite pilot")
    args.output.mkdir(parents=True)
    args.checkpoint_root.mkdir(parents=True)
    sources = source_fingerprints()
    config_hash = digest(args.config)
    baseline = json.loads(Path(cfg["baseline_config"]).read_text())
    records = [
        r
        for r in train_records(Path("data/generated/cpu-v1/levels.jsonl"))
        if r["solution_length"] <= cfg["train_max_solution_length"]
    ]
    order = list(range(len(records)))
    random.Random(cfg["seed"]).shuffle(order)
    if not records:
        raise ValueError("No eligible training levels")
    started = time.perf_counter()
    deadline = started + cfg["max_seconds"]
    summary: dict[str, Any] = {
        "status": "WIP",
        "source_sha256": sources,
        "config_sha256": config_hash,
        "initial_sft_sha256": cfg["initial_sft_sha256"],
        "seed": cfg["seed"],
        "train_eligible": len(records),
        "command": __import__("sys").argv,
        "optimizer_updates": 0,
        "groups": 0,
        "rollouts": 0,
        "zero_variance_groups": 0,
        "resume_checks": [],
        "reference_checks": [],
        "last_checkpoint": None,
    }

    def write() -> None:
        tmp = args.output / "summary.pending.json"
        tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        tmp.replace(args.output / "summary.json")

    state: dict[str, Any] = {
        "corpus_sha256": digest(Path("data/generated/cpu-v1/levels.jsonl")),
        "eligible_origins": [records[i]["board_sha256"] for i in order],
        "updates": 0,
        "groups": 0,
        "rollouts": 0,
        "zero_variance": 0,
        "consecutive_zero": 0,
        "cursor": 0,
        "resumed": False,
        "elapsed_seconds": 0.0,
    }
    bundle = None
    write()
    try:
        bundle = Bundle(cfg, baseline, records[order[0]])
        torch = bundle.torch
        torch.manual_seed(cfg["seed"])
        summary["reference_initial"] = bundle.reference.identity()
        summary["sampling"] = bundle.policy.decode_config.to_dict()
        initial_path = args.checkpoint_root / "group-000-update-000"
        state["elapsed_seconds"] = time.perf_counter() - started
        save_checkpoint(bundle, initial_path, state.copy(), config_hash, sources)
        summary["last_checkpoint"] = str(initial_path)
        summary["checkpoint_adapter_sha256"] = digest(initial_path / "adapter_model.safetensors")
        totals = {
            "attempts": 0,
            "invalid_outputs": 0,
            "illegal_actions": 0,
            "solves": 0,
            "truncations": 0,
            "generated_tokens": 0,
            "generation_seconds": 0.0,
        }
        reason = "max_updates"
        with (
            (args.output / "groups.jsonl").open("x") as group_stream,
            (args.output / "loss-terms.jsonl").open("x") as loss_stream,
            (args.output / "sample-stats.jsonl").open("x") as sample_stream,
        ):
            while state["updates"] < cfg["max_updates"]:
                if time.perf_counter() >= deadline:
                    reason = "wall_budget"
                    break
                if state["groups"] >= cfg["max_groups"]:
                    reason = "max_groups"
                    break
                if state["rollouts"] + 2 > cfg["max_rollouts"]:
                    reason = "max_rollouts"
                    break
                if state["consecutive_zero"] >= cfg["max_consecutive_zero_variance"]:
                    reason = "zero_variance_patience"
                    break
                if sources != source_fingerprints() or digest(args.config) != config_hash:
                    raise RuntimeError("Source/config drift")
                validate_inputs(cfg)
                record = records[order[state["cursor"] % len(order)]]
                state["cursor"] += 1
                bundle.policy.model.eval()
                group = []
                tick = time.perf_counter()
                for _ in range(2):
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("wall_budget_partial_group")
                    state["rollouts"] += 1
                    summary["rollouts_attempted"] = state["rollouts"]
                    summary["pending_group"] = state["groups"] + 1
                    write()
                    trajectory = rollout(
                        record["board"],
                        BudgetPolicy(bundle.policy, deadline),
                        RolloutConfig(**cfg["rollout"]),
                        RewardConfig(**baseline["rewards"]),
                        baseline["system_prompt"],
                    )
                    verify_trajectory(trajectory.to_json())
                    group.append(trajectory)
                    with (args.output / "rollouts.jsonl").open("a") as rollout_stream:
                        rollout_stream.write(
                            json.dumps(
                                {
                                    "call": state["rollouts"],
                                    "group": state["groups"] + 1,
                                    "origin": record["board_sha256"],
                                    "split": "train",
                                    "trajectory": json.loads(trajectory.to_json()),
                                }
                            )
                            + "\n"
                        )
                state["groups"] += 1
                rewards = [t.total_reward for t in group]
                adv = advantages(rewards)
                variance = sum((r - sum(rewards) / 2) ** 2 for r in rewards) / 2
                entry = {
                    "group": state["groups"],
                    "origin": record["board_sha256"],
                    "family": record["family"],
                    "split": "train",
                    "trajectories": [json.loads(t.to_json()) for t in group],
                    "rewards": rewards,
                    "reward_variance": variance,
                    "advantages": adv,
                    "rollout_seconds": time.perf_counter() - tick,
                    "solves": sum(t.solved for t in group),
                    "truncations": sum(t.truncated for t in group),
                    "invalid_outputs": sum(tn.invalid_output for t in group for tn in t.turns),
                    "illegal_actions": sum(
                        tn.result.observation.result in ("blocked", "invalid_action")
                        for t in group
                        for tn in t.turns
                    ),
                    "attempts": sum(len(t.turns) for t in group),
                }
                old_cache, ref_cache, stats = cache_group(
                    bundle, group, sample_stream, state["groups"]
                )
                entry.update(stats)
                if adv is None:
                    state["zero_variance"] += 1
                    state["consecutive_zero"] += 1
                    entry["skipped"] = True
                else:
                    state["consecutive_zero"] = 0
                    entry["update"] = update_group(
                        bundle,
                        group,
                        adv,
                        cfg,
                        deadline,
                        loss_stream,
                        state["groups"],
                        (old_cache, ref_cache),
                    )
                    state["updates"] += 1
                    entry["optimizer_update"] = state["updates"]
                    entry["skipped"] = False
                for key in [
                    "attempts",
                    "invalid_outputs",
                    "illegal_actions",
                    "solves",
                    "truncations",
                ]:
                    totals[key] += entry[key]
                totals["generated_tokens"] += sum(t.output_tokens for t in group)
                totals["generation_seconds"] += sum(
                    tn.generation.seconds for t in group for tn in t.turns
                )
                summary["totals"] = totals
                summary["generated_tokens_per_second"] = (
                    totals["generated_tokens"] / totals["generation_seconds"]
                    if totals["generation_seconds"]
                    else 0.0
                )
                summary["episodes_per_second"] = state["rollouts"] / (time.perf_counter() - started)
                entry["reference_check"] = bundle.reference.check(
                    bundle.policy.model, bundle.optimizer
                )
                group_stream.write(json.dumps(entry) + "\n")
                group_stream.flush()
                summary["reference_checks"].append(
                    {
                        "group": state["groups"],
                        "weights_sha256": bundle.reference.weights_sha,
                        "anchor_logps": bundle.reference.anchor_logps.tolist(),
                    }
                )
                summary.update(
                    {
                        "optimizer_updates": state["updates"],
                        "groups": state["groups"],
                        "rollouts": state["rollouts"],
                        "zero_variance_groups": state["zero_variance"],
                        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "run_seconds": time.perf_counter() - started,
                    }
                )
                path = (
                    args.checkpoint_root
                    / f"group-{state['groups']:03d}-update-{state['updates']:03d}"
                )
                state["elapsed_seconds"] = time.perf_counter() - started
                validate_resume_state(state, cfg)
                meta = save_checkpoint(bundle, path, state.copy(), config_hash, sources)
                summary["last_checkpoint"] = str(path)
                summary["checkpoint_adapter_sha256"] = meta["adapter_sha256"]
                summary.pop("pending_group", None)
                write()
                if (
                    not entry["skipped"]
                    and state["updates"] == cfg["resume_after_update"]
                    and not state["resumed"]
                ):
                    expected_reference = bundle.reference.identity()
                    expected_policy = parameter_hash(bundle.policy.model, torch)
                    del bundle
                    gc.collect()
                    torch.cuda.empty_cache()
                    bundle = Bundle(cfg, baseline, records[order[0]], path)
                    restored = restore_checkpoint(bundle, path, config_hash, sources)
                    bundle.reference.compare_identity(expected_reference)
                    if parameter_hash(bundle.policy.model, torch) != expected_policy:
                        raise RuntimeError("Actor resume mismatch")
                    if (
                        restored["corpus_sha256"]
                        != digest(Path("data/generated/cpu-v1/levels.jsonl"))
                        or restored["eligible_origins"] != state["eligible_origins"]
                    ):
                        raise RuntimeError("Resume data/sampler drift")
                    validate_resume_state(restored, cfg)
                    state = restored
                    state["resumed"] = True
                    summary["resume_checks"].append(
                        {
                            "after_update": state["updates"],
                            "reference_identical": True,
                            "actor_identical": True,
                            "optimizer_identical": True,
                            "budget_seconds_not_reset": time.perf_counter() - started,
                        }
                    )
                write()
                print(
                    json.dumps(
                        {
                            "updates": state["updates"],
                            "groups": state["groups"],
                            "skipped": state["zero_variance"],
                        }
                    ),
                    flush=True,
                )
        summary.update(
            {
                "status": "PARTIAL",
                "stopping_reason": reason,
                "run_seconds": time.perf_counter() - started,
                "reference_final": bundle.reference.check(bundle.policy.model, bundle.optimizer),
                "source_unchanged": sources == source_fingerprints(),
            }
        )
        if not summary["source_unchanged"] or digest(args.config) != config_hash:
            raise RuntimeError("Source/config drift")
        validate_inputs(cfg)
        write()
    except TimeoutError as error:
        summary.update(
            {
                "status": "PARTIAL",
                "stopping_reason": str(error),
                "inflight_work_may_be_incomplete": "pending_group" in summary,
                "run_seconds": time.perf_counter() - started,
            }
        )
        write()
    except BaseException as error:
        summary.update(
            {
                "status": "BLOCKED",
                "stopping_reason": f"{type(error).__name__}: {error}",
                "run_seconds": time.perf_counter() - started,
            }
        )
        write()
        raise


if __name__ == "__main__":
    main()
