"""Allowlisted private upload staging; CPU only, no credential files."""

import argparse
import ast
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sokoban.sft_data import load_examples


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    a = p.parse_args()
    accepted = json.loads(Path("results/sft-v1-accepted/manifest.json").read_text())
    if (
        sha(accepted["receipt"]) != accepted["receipt_sha256"]
        or accepted["receipt_sha256"]
        != "752fbd9cc5cbd06f6ba85d1befa7d6f723797b7696b8a7cbdf81daba49c06b1f"
    ):
        raise ValueError("Accepted SFT receipt changed")
    receipt = json.loads(Path(accepted["receipt"]).read_text())
    baseline_path = "configs/baseline-v1.json"
    if sha(baseline_path) != receipt["config_docs_sha256"][baseline_path]:
        raise ValueError("Accepted baseline changed")
    baseline = json.loads(Path(baseline_path).read_text())
    if sha(baseline["model_download_receipt"]) != baseline["model_download_sha256"]:
        raise ValueError("Pinned model download manifest changed")
    download = json.loads(Path(baseline["model_download_receipt"]).read_text())
    if (
        download["revision"] != baseline["model_revision"]
        or download["revision"] != receipt["model_revision"]
    ):
        raise ValueError("Pinned0.5B model revision mismatch")
    for name in ["adapter_model.safetensors", "adapter_config.json"]:
        path = "checkpoints/sokoban-qwen05b-sft-v1/" + name
        if sha(path) != receipt["artifacts_sha256"][path]:
            raise ValueError("Accepted initial adapter changed")
    root = Path("data/generated/kaggle-smoke-v1")
    if root.exists():
        raise ValueError("Never restage a frozen upload")
    work = root / "payload"
    work.mkdir(parents=True)
    corpus_accepted = json.loads(Path("results/sft-corpus-v2-accepted/manifest.json").read_text())
    if sha(corpus_accepted["receipt"]) != corpus_accepted["receipt_sha256"]:
        raise ValueError("Corrected corpus acceptance changed")
    corpus_receipt = json.loads(Path(corpus_accepted["receipt"]).read_text())
    for path in [
        "data/generated/sft-complete-v2/train.jsonl",
        "data/generated/sft-complete-v2/train.manifest.json",
        "data/generated/sft-complete-v2/train-teacher-trajectories.jsonl",
    ]:
        if sha(path) != corpus_receipt["artifacts_sha256"][path]:
            raise ValueError("Corrected corpus inputs changed")
    examples = load_examples(Path("data/generated/sft-complete-v2/train.jsonl"))
    longest = max(examples, key=lambda e: len(e.input_ids))
    shortest = min((e for e in examples if e.turn == 0), key=lambda e: len(e.input_ids))
    selected = [shortest, longest]
    raw = [
        json.loads(x)
        for x in Path("data/generated/sft-complete-v2/train.jsonl").read_text().splitlines()
    ]
    (work / "fixture.jsonl").write_text(
        "".join(
            json.dumps(next(r for r in raw if r["origin"] == e.origin and r["turn"] == e.turn))
            + "\n"
            for e in selected
        )
    )
    traces = [
        json.loads(x)
        for x in Path("data/generated/sft-complete-v2/train-teacher-trajectories.jsonl")
        .read_text()
        .splitlines()
    ]
    trace = next(t["trajectory"] for t in traces if t["origin"] == shortest.origin)
    (work / "fixture-trajectory.json").write_text(json.dumps(trace))
    shutil.copyfile("configs/baseline-v1.json", work / "baseline.json")
    pending = ["sft_train", "sft_data", "hf_policy"]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = Path("src/sokoban") / (name + ".py")
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                pending.append(node.module)
        dest = work / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    shutil.copyfile("src/sokoban/__init__.py", work / "src/sokoban/__init__.py")
    download = json.loads(Path("results/model-download/manifest.json").read_text())
    (work / "model").mkdir()
    for name, info in download["files"].items():
        source = Path(download["snapshot"]) / name
        if sha(source) != info["sha256"]:
            raise ValueError("Pinned base model changed")
        shutil.copyfile(source, work / "model" / name)
    (work / "adapter").mkdir()
    for name in ["adapter_model.safetensors", "adapter_config.json"]:
        shutil.copyfile(Path("checkpoints/sokoban-qwen05b-sft-v1") / name, work / "adapter" / name)
    plan = {
        "model_id": download["model_id"],
        "model_revision": download["revision"],
        "initialization": "accepted SFT; disposable smoke output only, never memorization adapter",
        "seed": 62001,
        "optimizer_updates": 1,
        "hard_seconds": 900,
        "packages": [
            "transformers==4.51.3",
            "peft==0.15.2",
            "tokenizers==0.21.4",
            "accelerate==1.6.0",
            "huggingface_hub==0.30.2",
            "safetensors==0.5.3",
            "regex==2024.11.6",
        ],
        "fixture": [
            {"origin": e.origin, "turn": e.turn, "length": len(e.input_ids), "split": "train"}
            for e in selected
        ],
        "upload_source_modules": sorted(seen),
        "local_GPU": False,
    }
    (work / "plan.json").write_text(json.dumps(plan, indent=2))
    upload = root / "dataset"
    upload.mkdir()
    files = {str(p.relative_to(work)): sha(p) for p in work.rglob("*") if p.is_file()}
    with tarfile.open(upload / "inputs.tar", "w") as tar:
        for relative in sorted(files):
            tar.add(work / relative, arcname=relative, recursive=False)
    manifest = {
        "files_sha256": files,
        "archive_sha256": sha(upload / "inputs.tar"),
        "scope": "train-only fixture + pinned0.5B + acceptedSFT + exact source closure",
    }
    (upload / "input-manifest.json").write_text(json.dumps(manifest, indent=2))
    (upload / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": a.account + "/sokoban-private-smoke-v1",
                "title": "Sokoban Private Smoke V1",
                "licenses": [{"name": "other"}],
            },
            indent=2,
        )
    )
    kernel = root / "kernel"
    kernel.mkdir()
    shutil.copyfile("scripts/kaggle_smoke_job.py", kernel / "job.py")
    metadata = {
        "id": a.account + "/sokoban-private-smoke-v1",
        "title": "Sokoban Private Smoke V1",
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [a.account + "/sokoban-private-smoke-v1"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(
        json.dumps(
            {
                "files": len(files),
                "payload_bytes": sum((work / f).stat().st_size for f in files),
                "fixture_lengths": [len(e.input_ids) for e in selected],
                "archive_sha256": manifest["archive_sha256"],
                "kernel": metadata["id"],
                "private": True,
            }
        )
    )


if __name__ == "__main__":
    main()
