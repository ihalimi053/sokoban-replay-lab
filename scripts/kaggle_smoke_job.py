"""One disposable remote update; refuse execution outside Kaggle."""

import base64
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import resource
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(out, input_manifest=None, work_root=None):
    start = time.monotonic()

    def timeout(signum, frame):
        raise TimeoutError("Remote smoke cooperative wall budget780s")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(780)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU_ALLOCATION_FAILED: CUDA unavailable; no CPU/local fallback")
    gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    embedded = globals().get("SMOKE_INPUT_B64")
    if input_manifest is not None:
        manifest_path = Path(input_manifest)
        archive = manifest_path.with_name("inputs.tar")
    elif embedded:
        manifest_path = Path("/tmp/sokoban-inline-manifest.json")
        manifest_path.write_text(globals()["SMOKE_MANIFEST_JSON"])
        archive = Path("/tmp/sokoban-inline-inputs.tar.gz")
        archive.write_bytes(base64.b64decode(embedded, validate=True))
    else:
        matches = list(Path("/kaggle/input").rglob("input-manifest.json"))
        if len(matches) != 1:
            raise ValueError("Exactly one explicit smoke input required")
        manifest_path = matches[0]
        archive = manifest_path.with_name("inputs.tar")
    manifest = json.loads(manifest_path.read_text())
    if not embedded:
        archive = manifest_path.with_name(manifest.get("archive_filename", "inputs.tar"))
    if sha(archive) != manifest["archive_sha256"]:
        raise ValueError("Upload archive hash mismatch")
    root = Path(work_root) if work_root is not None else Path("/tmp/sokoban-smoke-input")
    root.mkdir(exist_ok=False)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        if any(
            not m.isfile() or Path(m.name).is_absolute() or ".." in Path(m.name).parts
            for m in members
        ):
            raise ValueError("Unsafe archive entry")
        if {m.name for m in members} != set(manifest["files_sha256"]):
            raise ValueError("Upload allowlist mismatch")
        tar.extractall(root, filter="data")
    if any(sha(root / p) != h for p, h in manifest["files_sha256"].items()):
        raise ValueError("Remote input hash mismatch")
    plan = json.loads((root / "plan.json").read_text())
    # Inline upload carries the adapter/data/source; public model bytes are fetched
    # only here on Kaggle, always at the accepted immutable revision and SHA256.
    for name, info in plan.get("model_files", {}).items():
        if Path(name).name != name:
            raise ValueError("Unsafe pinned model filename")
        target = root / "model" / name
        target.parent.mkdir(exist_ok=True)
        url = (
            "https://huggingface.co/"
            + plan["model_id"]
            + "/resolve/"
            + plan["model_revision"]
            + "/"
            + name
            + "?download=true"
        )
        try:
            with urllib.request.urlopen(url, timeout=45) as response, target.open("wb") as f:
                while block := response.read(4 * 1024 * 1024):
                    f.write(block)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Pinned model download failed: {name}, HTTP{error.code}") from None
        if sha(target) != info["sha256"] or target.stat().st_size != info["bytes"]:
            raise ValueError("Pinned remote model bytes mismatch: " + name)
    deps = Path("/tmp/sokoban-smoke-deps")
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-deps",
        "--target",
        str(deps),
    ] + plan["packages"]
    with (out / "install.log").open("w") as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=300)
    sys.path.insert(0, str(deps))
    sys.path.insert(0, str(root / "src"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for specification in plan["packages"]:
        package, version = specification.split("==")
        if importlib.metadata.version(package) != version:
            raise RuntimeError("Pinned package mismatch: " + package)
    (out / "packages.json").write_text(
        json.dumps(
            {
                d.metadata["Name"]: d.version
                for d in reversed(list(importlib.metadata.distributions()))
                if d.metadata["Name"]
            },
            indent=2,
            sort_keys=True,
        )
    )
    import peft

    from sokoban.hf_policy import HFPolicy
    from sokoban.reward import RewardConfig
    from sokoban.rollout import RolloutConfig, rollout, verify_trajectory
    from sokoban.sft_data import SFTExample, causal_parts
    from sokoban.sft_train import action_loss

    policy = HFPolicy(str(root / "model"), plan["seed"])
    model = peft.PeftModel.from_pretrained(policy.model, root / "adapter", is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    params = [v for v in model.parameters() if v.requires_grad]
    if not params or any(
        "lora_" not in n or v.dtype != torch.float32
        for n, v in model.named_parameters()
        if v.requires_grad
    ):
        raise ValueError("Only fp32 LoRA may train")
    examples = []
    for line in (root / "fixture.jsonl").read_text().splitlines():
        row = json.loads(line)
        e = SFTExample(
            **(row | {"input_ids": tuple(row["input_ids"]), "labels": tuple(row["labels"])})
        )
        causal_parts(e)
        ids = tuple(policy.tokenizer.encode(e.prompt, add_special_tokens=False))
        target = tuple(policy.tokenizer.encode(e.action, add_special_tokens=False)) + (
            policy.tokenizer.eos_token_id,
        )
        if ids + target != e.input_ids or e.labels != (-100,) * len(ids) + target:
            raise ValueError("Remote fixture token/label mismatch")
        examples.append(e)
    if (
        len(examples) != 2
        or plan["optimizer_updates"] != 1
        or [len(e.input_ids) for e in examples] != [f["length"] for f in plan["fixture"]]
    ):
        raise ValueError("Frozen two-example/one-update scope mismatch")
    initial = {
        k: v.detach().cpu().clone() for k, v in peft.get_peft_model_state_dict(model).items()
    }
    if len(initial) != 96:
        raise ValueError("Expected96adapter tensors")
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0)
    optimizer.zero_grad(set_to_none=True)
    tick = time.monotonic()
    losses = []
    for e in examples:
        loss = action_loss(model, e, torch)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite loss")
        losses.append(loss.item())
        (loss / len(examples)).backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
    if not math.isfinite(norm) or norm == 0:
        raise RuntimeError("No finite learning signal")
    optimizer.step()
    torch.cuda.synchronize()
    step_seconds = time.monotonic() - tick
    final = {k: v.detach().cpu().clone() for k, v in peft.get_peft_model_state_dict(model).items()}
    if any(not torch.isfinite(v).all().item() for v in final.values()) or all(
        torch.equal(final[k], initial[k]) for k in final
    ):
        raise RuntimeError("Nonfinite or unchanged adapter")
    adapter = out / "adapter"
    model.eval()
    with torch.no_grad():
        expected_loss = action_loss(model, examples[0], torch).item()
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    del optimizer
    base = model.unload()
    reloaded = peft.PeftModel.from_pretrained(base, adapter, is_trainable=False)
    reloaded.eval()
    actual = peft.get_peft_model_state_dict(reloaded)
    if set(actual) != set(final) or any(
        not torch.equal(actual[k].detach().cpu(), v) for k, v in final.items()
    ):
        raise RuntimeError("Adapter reload tensor mismatch")
    with torch.no_grad():
        actual_loss = action_loss(reloaded, examples[0], torch).item()
    if (
        not math.isfinite(expected_loss)
        or not math.isfinite(actual_loss)
        or abs(actual_loss - expected_loss) > 0.01
    ):
        raise RuntimeError("Adapter reload loss mismatch")
    policy.model = reloaded
    baseline = json.loads((root / "baseline.json").read_text())
    reference = json.loads((root / "fixture-trajectory.json").read_text())
    trajectory = rollout(
        reference["initial_board"],
        policy,
        replace(RolloutConfig(**baseline["rollout"]), action_budget=4),
        RewardConfig(**baseline["rewards"]),
        baseline["system_prompt"],
    )
    verify_trajectory(trajectory.to_json())
    (out / "model-trajectory.json").write_text(trajectory.to_json())
    (out / "teacher-trajectory.json").write_text(json.dumps(reference))
    verify_trajectory(json.dumps(reference))
    metrics = {
        "status": "PARTIAL",
        "scope": "one disposable SFT optimizer update, not an evaluation",
        "GPU": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {
            k: importlib.metadata.version(k)
            for k in [
                "transformers",
                "peft",
                "tokenizers",
                "accelerate",
                "huggingface_hub",
                "safetensors",
            ]
        },
        "model_revision": plan["model_revision"],
        "seed": plan["seed"],
        "optimizer_updates": 1,
        "fixture_lengths": [len(e.input_ids) for e in examples],
        "losses": losses,
        "gradient_norm_preclip": norm,
        "step_seconds": step_seconds,
        "adapter_tensors": len(final),
        "reload_tensors_exact": True,
        "saved_loss": expected_loss,
        "reloaded_loss": actual_loss,
        "input_manifest_sha256": sha(manifest_path),
        "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "seconds": time.monotonic() - start,
        "validation_test_access": False,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


def main():
    if not Path("/kaggle/input").is_dir() or not Path("/kaggle/working").is_dir():
        raise SystemExit("REMOTE KAGGLE ONLY: local GPU execution prohibited")
    out = Path("/kaggle/working/smoke")
    out.mkdir(exist_ok=False)
    failed = False
    with (out / "job.log").open("w") as log, contextlib.redirect_stdout(log):
        try:
            run(out)
        except BaseException as e:
            (out / "failure.json").write_text(json.dumps({"status": "BLOCKED", "error": repr(e)}))
            traceback.print_exc(file=log)
            failed = True
    receipt = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}
    (out / "output-manifest.json").write_text(json.dumps(receipt, indent=2))
    print("Smoke output receipt SHA256", sha(out / "output-manifest.json"), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
