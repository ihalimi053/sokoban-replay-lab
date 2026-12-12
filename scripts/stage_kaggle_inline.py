"""CPU-only small direct-kernel payload after bounded dataset-transfer failure."""

import base64
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


def main():
    source = Path("data/generated/kaggle-smoke-v1/payload")
    frozen = json.loads(Path("results/kaggle-smoke-v1/input-freeze.json").read_text())
    for name, value in frozen["files_sha256"].items():
        if sha(name) != value:
            raise ValueError("Original unsubmitted staging changed")
    root = Path("data/generated/kaggle-smoke-inline-v1")
    root.mkdir(exist_ok=False)
    payload = root / "payload"
    payload.mkdir()
    old_manifest = json.loads(
        Path("data/generated/kaggle-smoke-v1/dataset/input-manifest.json").read_text()
    )
    for relative, value in old_manifest["files_sha256"].items():
        if sha(source / relative) != value:
            raise ValueError("Certified input bytes changed")
        if relative.startswith("model/"):
            continue
        dest = payload / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, dest)
    plan = json.loads((payload / "plan.json").read_text())
    download = json.loads(Path("results/model-download/manifest.json").read_text())
    baseline = json.loads((payload / "baseline.json").read_text())
    if (
        sha("results/model-download/manifest.json") != baseline["model_download_sha256"]
        or download["revision"] != plan["model_revision"]
    ):
        raise ValueError("Pinned remote download reference changed")
    plan["model_files"] = download["files"]
    plan["transport"] = "private inline allowlist; pinned model files downloaded on Kaggle"
    (payload / "plan.json").write_text(json.dumps(plan, indent=2))
    archive = root / "inputs.tar.gz"
    files = {str(p.relative_to(payload)): sha(p) for p in payload.rglob("*") if p.is_file()}
    with tarfile.open(archive, "w:gz") as tar:
        for name in sorted(files):
            tar.add(payload / name, arcname=name, recursive=False)
    manifest = {
        "files_sha256": files,
        "archive_sha256": sha(archive),
        "scope": "twoTRAINfixtures/acceptedSFT/source only; remote pinned model download",
    }
    text = json.dumps(manifest, indent=2)
    (root / "input-manifest.json").write_text(text)
    kernel = root / "kernel"
    kernel.mkdir()

    def constant(name, value):
        return (
            name
            + " = (\n"
            + "".join("    " + repr(value[i : i + 60]) + "\n" for i in range(0, len(value), 60))
            + ")\n"
        )

    encoded = base64.b64encode(archive.read_bytes()).decode()
    constants = constant("SMOKE_INPUT_B64", encoded) + constant("SMOKE_MANIFEST_JSON", text)
    code = Path("scripts/kaggle_smoke_job.py").read_text()
    marker = 'if __name__ == "__main__":\n    main()'
    if code.count(marker) != 1:
        raise ValueError("Remote entry boundary changed")
    code = code.replace(marker, constants + "\n\n" + marker)
    compile(code, "kaggle-inline-job", "exec")
    (kernel / "job.py").write_text(code)
    meta = json.loads(
        Path("data/generated/kaggle-smoke-v1/kernel/kernel-metadata.json").read_text()
    )
    owner = meta["id"].split("/", 1)[0]
    meta.update(
        id=f"{owner}/sokoban-private-smoke-inline-v1",
        title="Sokoban Private Smoke Inline V1",
        dataset_sources=[],
    )
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(
        json.dumps(
            {
                "files": len(files),
                "kernel_bytes": (kernel / "job.py").stat().st_size,
                "archive_sha256": manifest["archive_sha256"],
                "kernel": meta["id"],
                "private": meta["is_private"],
            }
        )
    )


if __name__ == "__main__":
    main()
