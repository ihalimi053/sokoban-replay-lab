"""Stage a small private input dataset and a kernel below Kaggle's1MB limit."""

import json
import shutil
import tarfile
from pathlib import Path

from stage_kaggle_inline import sha


def main():
    source = Path("data/generated/kaggle-smoke-inline-v1/payload")
    old = json.loads(Path("data/generated/kaggle-smoke-inline-v1/input-manifest.json").read_text())
    root = Path("data/generated/kaggle-smoke-small-v2")
    root.mkdir(exist_ok=False)
    payload = root / "payload"
    payload.mkdir()
    for name, h in old["files_sha256"].items():
        if sha(source / name) != h:
            raise ValueError("Certified small payload changed")
        p = payload / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, p)
    plan = json.loads((payload / "plan.json").read_text())
    plan["transport"] = "private smalldataset input; pinned model downloaded on Kaggle"
    (payload / "plan.json").write_text(json.dumps(plan, indent=2))
    dataset = root / "dataset"
    dataset.mkdir()
    files = {str(p.relative_to(payload)): sha(p) for p in payload.rglob("*") if p.is_file()}
    archive = dataset / "inputs.bin"
    with tarfile.open(archive, "w:gz") as tar:
        for name in sorted(files):
            tar.add(payload / name, arcname=name, recursive=False)
    manifest = {
        "files_sha256": files,
        "archive_sha256": sha(archive),
        "archive_filename": "inputs.bin",
        "scope": "twoTRAINfixtures/acceptedSFT/source;9pinned remote model files",
    }
    (dataset / "input-manifest.json").write_text(json.dumps(manifest, indent=2))
    meta = json.loads(
        Path("data/generated/kaggle-smoke-v1/kernel/kernel-metadata.json").read_text()
    )
    owner = meta["id"].split("/", 1)[0]
    (dataset / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{owner}/sokoban-private-smoke-input-v2",
                "title": "Sokoban Private Smoke Input V2",
                "licenses": [{"name": "other"}],
            },
            indent=2,
        )
    )
    kernel = root / "kernel"
    kernel.mkdir()
    shutil.copyfile("scripts/kaggle_smoke_job.py", kernel / "job.py")
    if (kernel / "job.py").stat().st_size >= 1_000_000:
        raise ValueError("Kaggle source must be under1MB")
    meta.update(
        id=f"{owner}/sokoban-private-smoke-v2",
        title="Sokoban Private Smoke V2",
        dataset_sources=[f"{owner}/sokoban-private-smoke-input-v2"],
    )
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(
        json.dumps(
            {
                "files": len(files),
                "archive_bytes": archive.stat().st_size,
                "kernel_bytes": (kernel / "job.py").stat().st_size,
                "archive_sha256": manifest["archive_sha256"],
                "private": True,
            }
        )
    )


if __name__ == "__main__":
    main()
