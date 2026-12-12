"""Resolve and download one immutable inference checkpoint, keeping weights out of Git."""

import hashlib
import importlib
import json
from pathlib import Path


def main() -> None:
    destination = Path("results/model-download/manifest.json")
    if destination.exists():
        raise RuntimeError("Download receipt exists; do not overwrite provenance")
    hub = importlib.import_module("huggingface_hub")
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    info = hub.HfApi().model_info(model_id)
    revision = info.sha
    if len(revision) != 40:
        raise RuntimeError("Expected immutable model commit")
    snapshot = Path(
        hub.snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "merges.txt",
                "vocab.json",
                "README.md",
                "LICENSE*",
            ],
            max_workers=2,
        )
    )
    files = {}
    for p in sorted(snapshot.iterdir()):
        if p.is_file():
            digest = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files[p.name] = {"sha256": digest.hexdigest(), "bytes": p.stat().st_size}
    record = {
        "model_id": model_id,
        "revision": revision,
        "snapshot": str(snapshot),
        "files": files,
        "license": "apache-2.0",
        "untouched": True,
        "source": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        stream.write(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
