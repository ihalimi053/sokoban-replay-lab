"""Collect greedy training-only rollouts from one approved history adapter."""

import argparse
import importlib
import importlib.metadata
import json
import os
import resource
import sys
import time
from pathlib import Path

from sokoban.hf_policy import HFPolicy
from sokoban.model_baseline import digest, digest_text
from sokoban.reward import RewardConfig
from sokoban.rollout import RolloutConfig, rollout, verify_trajectory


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
    import torch

    started = time.monotonic()
    plan = json.loads((args.root / "plan.json").read_text())
    baseline = json.loads((args.root / "baseline.json").read_text())
    expected = json.loads((args.root / "input-manifest.json").read_text())
    if args.seed not in plan["seeds"] or any(
        digest(args.root / name) != sha for name, sha in expected.items()
    ):
        raise ValueError("Frozen collection input changed")
    levels = json.loads((args.root / "starts.json").read_text())
    if (
        len(levels) != 12
        or len({row["family"] for row in levels}) != 12
        or any(
            row["split"] != "train" or digest_text(row["board"]) != row["board_sha256"]
            for row in levels
        )
    ):
        raise ValueError("Expected 12 distinct training families")
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_name(0) != "Tesla T4"
        or torch.__version__ != plan["expected_torch"]
    ):
        raise RuntimeError("Runtime differs from verified T4 configuration")
    versions = {}
    for spec in plan["packages"]:
        name, version = spec.split("==")
        module = importlib.import_module(name.replace("-", "_"))
        if (
            importlib.metadata.version(name) != version
            or not Path(module.__file__).resolve().is_relative_to("/tmp/sokoban-paired-deps")
            or (name != "regex" and module.__version__ != version)
        ):
            raise RuntimeError(f"Pinned runtime import differs for {name}")
        versions[name] = {
            "metadata": version,
            "module": getattr(module, "__version__", None),
            "path": module.__file__,
        }

    adapter = args.root / "adapters" / str(args.seed)
    checkpoint_hash = digest(adapter / "adapter_model.safetensors")
    policy = HFPolicy(str(args.root / "model"), baseline["seed"])
    peft = importlib.import_module("peft")
    policy.model = peft.PeftModel.from_pretrained(policy.model, adapter, is_trainable=False)
    policy.model.requires_grad_(False).eval()
    args.out.mkdir(exist_ok=False)
    config = RolloutConfig(**baseline["rollout"])
    rewards = RewardConfig(**baseline["rewards"])
    with (args.out / "episodes.jsonl").open("x") as stream:
        for row in levels:
            t = rollout(row["board"], policy, config, rewards, baseline["system_prompt"])
            encoded = t.to_json()
            verify_trajectory(encoded)
            stream.write(
                json.dumps(
                    {
                        "origin": row["board_sha256"],
                        "family": row["family"],
                        "split": "train",
                        "seed": args.seed,
                        "adapter_sha256": checkpoint_hash,
                        "trajectory": json.loads(encoded),
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            stream.flush()
    (args.out / "collection.json").write_text(
        json.dumps(
            {
                "episodes": len(levels),
                "seed": args.seed,
                "adapter_sha256": checkpoint_hash,
                "plan_sha256": digest(args.root / "plan.json"),
                "input_manifest_sha256": digest(args.root / "input-manifest.json"),
                "seconds": time.monotonic() - started,
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "torch_path": torch.__file__,
                "cuda": torch.version.cuda,
                "python": sys.version,
                "packages": versions,
                "optimizer_updates": 0,
                "decode_config": policy.decode_config.to_dict(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
