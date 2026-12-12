"""Explicit train/validation-only upload allowlist and immutable bundle hashes."""

import ast
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from sokoban.model_baseline import source_fingerprints

ROOT = Path("data/generated/fresh-reset-v1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    prepared = json.loads((ROOT / "prepared.json").read_text())
    for name, h in prepared["files_sha256"].items():
        assert sha(ROOT / name) == h
    package = ROOT / "package"
    package.mkdir(exist_ok=False)
    allowed = [
        "pass1.jsonl",
        "pass2-A.jsonl",
        "pass2-B.jsonl",
        "pair-ledger.jsonl",
        "validation-starts.jsonl",
        "validation-probes.jsonl",
        "baseline.json",
        "plan.json",
    ]
    for name in allowed:
        shutil.copyfile(ROOT / name, package / name)
    (package / "src/sokoban").mkdir(parents=True)
    for p in Path("src/sokoban").glob("*.py"):
        shutil.copyfile(p, package / "src/sokoban" / p.name)
    for name in ["fresh_reset_job.py", "kaggle_gpu_probe.py"]:
        shutil.copyfile(Path("scripts") / name, package / name)
    source = Path("scripts/run_repeatability.py").read_text()
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "bounded_process"
    )
    (package / "process_control.py").write_text(
        "import os\nimport signal\nimport subprocess\n\n\n"
        + ast.get_source_segment(source, node)
        + "\n"
    )
    files = {str(p.relative_to(package)): sha(p) for p in package.rglob("*") if p.is_file()}
    (package / "input-manifest.json").write_text(json.dumps(files, indent=2, sort_keys=True))
    archive = ROOT / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for p in sorted(package.rglob("*")):
            if p.is_file():
                tar.add(p, arcname=str(p.relative_to(package)), recursive=False)
    remote = (
        Path("scripts/fresh_reset_remote.py").read_text().replace("__BUNDLE_SHA__", sha(archive))
    )
    (ROOT / "execute.py").write_text(remote)
    manifest = {
        "status": "WIP_REVIEW_REQUIRED",
        "bundle_sha256": sha(archive),
        "execute_sha256": sha(ROOT / "execute.py"),
        "input_manifest_sha256": sha(package / "input-manifest.json"),
        "files_sha256": files,
        "source_sha256": source_fingerprints(),
        "prepared_sha256": sha(ROOT / "prepared.json"),
        "no_test": True,
        "no_adapter_upload": True,
    }
    (ROOT / "upload-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(
        json.dumps(
            {
                "files": len(files),
                "bundle_bytes": archive.stat().st_size,
                "bundle_sha256": sha(archive),
            }
        )
    )


if __name__ == "__main__":
    main()
