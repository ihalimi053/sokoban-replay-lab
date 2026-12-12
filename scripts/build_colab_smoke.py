"""Build one self-contained Colab notebook from the certified train-only fixture."""

import ast
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path("data/generated/colab-smoke-v1")
    root.mkdir(parents=True, exist_ok=False)
    payload = root / "payload"
    payload.mkdir()
    old_root = Path("data/generated/kaggle-smoke-small-v2")
    original = json.loads((old_root / "dataset/input-manifest.json").read_text())
    for relative, expected in original["files_sha256"].items():
        source = old_root / "payload" / relative
        if sha(source) != expected:
            raise ValueError("Certified train-only smoke inputs changed")
        dest = payload / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    plan = json.loads((payload / "plan.json").read_text())
    plan.update(
        platform="google_colab", transport="single private notebook; no Kaggle API or credentials"
    )
    (payload / "plan.json").write_text(json.dumps(plan, indent=2))
    package = root / "package"
    package.mkdir()
    files = {str(p.relative_to(payload)): sha(p) for p in payload.rglob("*") if p.is_file()}
    with tarfile.open(package / "inputs.bin", "w:gz") as tar:
        for name in sorted(files):
            tar.add(payload / name, arcname=name, recursive=False)
    manifest = {
        "files_sha256": files,
        "archive_sha256": sha(package / "inputs.bin"),
        "archive_filename": "inputs.bin",
        "scope": "two TRAIN fixtures/acceptedSFT/reviewed source; no heldout",
    }
    (package / "input-manifest.json").write_text(json.dumps(manifest, indent=2))
    for name in ["colab_smoke_job.py", "kaggle_smoke_job.py", "kaggle_gpu_probe.py"]:
        shutil.copyfile(Path("scripts") / name, package / name)
    supervisor = Path("scripts/run_repeatability.py").read_text()
    function = next(
        n
        for n in ast.parse(supervisor).body
        if isinstance(n, ast.FunctionDef) and n.name == "bounded_process"
    )
    controller = (
        "import os\nimport signal\nimport subprocess\n\n\n"
        + ast.get_source_segment(supervisor, function)
        + "\n"
    )
    (package / "process_control.py").write_text(controller)
    outer = {p.name: sha(p) for p in package.iterdir()}
    archive = root / "colab-bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in sorted(outer):
            tar.add(package / name, arcname=name, recursive=False)
    encoded = base64.b64encode(archive.read_bytes()).decode()
    literal = (
        "BUNDLE_B64 = (\n"
        + "".join("    " + repr(encoded[i : i + 60]) + "\n" for i in range(0, len(encoded), 60))
        + ")\n"
    )
    setup = (
        Path("scripts/colab_notebook_setup.py.txt")
        .read_text()
        .replace("__BUNDLE_LITERAL__", literal)
        .replace("__BUNDLE_SHA__", sha(archive))
        .replace("__OUTER_MANIFEST__", repr(outer))
    )
    probe = Path("scripts/colab_notebook_probe.py.txt").read_text()
    smoke = Path("scripts/colab_notebook_smoke.py.txt").read_text()
    finish = Path("scripts/colab_notebook_finish.py.txt").read_text()
    intro = """# Sokoban0.5B Colab smoke test

1. Keep this notebook private: it embeds the accepted SFT adapter and two TRAIN-only fixtures.
2. Select **Runtime → Change runtime type → a free GPU**, then **Runtime → Run all**.
3. Allow the final results ZIP to download. It contains the adapter, measurements and replay
evidence.

This is one disposable SFT optimizer update, not the paired experiment. CUDA must pass before
model download/training. No Kaggle account, API credentials, Drive mount, local GPU, validation
or test data is used. The base model is Qwen2.5-0.5B-Instruct at immutable
revision7ae557604adf67be50417f59c2c2f167def9a775; all downloaded files are hash-checked. Two
complete supervised fixtures have lengths179/1859. Only assistant action+EOS targets are
trained. Core budgets:120s probe,780s smoke with900s controller. Do not upgrade to paid compute;
free hardware availability varies.

Run once. Each Run-all invocation creates its own output folder. No keepalive, SSH, serving or
automatic retry is used. If a check fails, return the diagnostic ZIP instead of continuing to
training.
"""
    intro += "\nAfter downloading the ZIP, select Runtime → Disconnect and delete runtime.\n"
    cells = [
        {
            "cell_type": "markdown",
            "id": "instructions",
            "metadata": {},
            "source": intro.splitlines(True),
        }
    ]
    for i, code in enumerate([setup, probe, smoke, finish]):
        sorted_code = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--select",
                "I",
                "--fix",
                "--stdin-filename",
                "colabcell.py",
                "-",
            ],
            input=code,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        code = subprocess.run(
            [sys.executable, "-m", "ruff", "format", "--stdin-filename", "colabcell.py", "-"],
            input=sorted_code,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        compile(code, f"colab-cell-{i}", "exec")
        cells.append(
            {
                "cell_type": "code",
                "id": f"step-{i}",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": code.splitlines(True),
            }
        )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": "Sokoban_05B_Colab_Smoke.ipynb", "provenance": []},
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    path = root / "Sokoban_05B_Colab_Smoke.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n")
    receipt = {
        "status": "PARTIAL",
        "scope": "CPU-built Colab notebook; no Colab execution claimed",
        "notebook_sha256": sha(path),
        "outer_archive_sha256": sha(archive),
        "outer_files_sha256": outer,
        "inner_files_sha256": files,
        "fixture_lengths": [f["length"] for f in plan["fixture"]],
        "model_revision": plan["model_revision"],
        "optimizer_update_limit": 1,
        "validation_test_access": False,
        "new_environment_or_package_install": False,
        "template_sha256": {
            str(p): sha(p) for p in Path("scripts").glob("colab_notebook_*.py.txt")
        },
    }
    (root / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "notebook": str(path),
                "bytes": path.stat().st_size,
                "input_files": len(files),
                "fixture_lengths": receipt["fixture_lengths"],
                "notebook_sha256": receipt["notebook_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
