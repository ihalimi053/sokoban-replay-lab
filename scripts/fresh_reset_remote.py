"""Colab kernel controller: setup or one bounded seed; export artifacts even on failure."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

BUNDLE_SHA = "__BUNDLE_SHA__"
ROOT = Path("/content/fresh-reset-v1")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_inputs():
    manifest = json.loads((ROOT / "input-manifest.json").read_text())
    for name, expected in manifest.items():
        p = (ROOT / name).resolve()
        assert p.is_relative_to(ROOT) and sha(p) == expected, name


def export(directory):
    archive = directory.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in directory.rglob("*"):
            if p.is_file():
                z.write(p, str(p.relative_to(directory)))
    print("CLI_ARTIFACT=" + json.dumps({"path": str(archive), "sha256": sha(archive)}), flush=True)


def setup():
    archive = Path("/content/sokoban-fresh-reset.tar.gz")
    assert sha(archive) == BUNDLE_SHA
    ROOT.mkdir(exist_ok=False)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert len({m.name for m in members}) == len(members)
        assert all(
            m.isfile() and not Path(m.name).is_absolute() and ".." not in Path(m.name).parts
            for m in members
        )
        tar.extractall(ROOT, filter="data")
    verify_inputs()
    out = ROOT / "setup"
    out.mkdir()
    started = time.monotonic()
    try:
        # Actual device gate before dependencies, model download or model loading.
        probe = runpy.run_path(str(ROOT / "kaggle_gpu_probe.py"))["run"](out)
        assert probe["status"] == "PASS" and probe["devices"] == ["Tesla T4"]
        assert probe["tensor_result"] == [2.0] * 4
        plan = json.loads((ROOT / "plan.json").read_text())
        deps = Path("/tmp/sokoban-paired-deps")
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "--target",
            str(deps),
            *plan["packages"],
        ]
        with (out / "install.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        model = ROOT / "model"
        model.mkdir()
        for name, info in plan["model_files"].items():
            assert Path(name).name == name
            url = (
                "https://huggingface.co/"
                + plan["model_id"]
                + "/resolve/"
                + plan["model_revision"]
                + "/"
                + name
                + "?download=true"
            )
            with (
                urllib.request.urlopen(url, timeout=60) as response,
                (model / name).open("wb") as f,
            ):
                while block := response.read(4194304):
                    f.write(block)
            assert (
                sha(model / name) == info["sha256"]
                and (model / name).stat().st_size == info["bytes"]
            )
        (out / "ready.json").write_text(
            json.dumps(
                {
                    "status": "READY",
                    "bundle_sha256": BUNDLE_SHA,
                    "model_files": plan["model_files"],
                    "seconds": time.monotonic() - started,
                }
            )
        )
    finally:
        (out / "output-manifest.json").write_text(
            json.dumps(
                {
                    p.name: sha(p)
                    for p in out.iterdir()
                    if p.is_file() and p.name != "output-manifest.json"
                }
            )
        )
        export(out)


def pair():
    verify_inputs()
    assert json.loads((ROOT / "setup/ready.json").read_text())["bundle_sha256"] == BUNDLE_SHA
    seed = int(os.environ["SOKOBAN_SEED"])
    assert seed in json.loads((ROOT / "plan.json").read_text())["seeds"]
    out = ROOT / ("seed-" + str(seed))
    bounded = runpy.run_path(str(ROOT / "process_control.py"))["bounded_process"]
    env = os.environ.copy()
    env["PYTHONPATH"] = "/tmp/sokoban-paired-deps:" + str(ROOT / "src")
    env["HF_HUB_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    # bounded_process inherits this kernel environment; no subprocess shell.
    os.environ.update(
        {k: env[k] for k in ["PYTHONPATH", "HF_HUB_OFFLINE", "TOKENIZERS_PARALLELISM"]}
    )
    logpath = ROOT / ("seed-" + str(seed) + "-controller.log")
    started = time.monotonic()
    code = -1
    try:
        with logpath.open("w") as log:
            code = bounded(
                [
                    sys.executable,
                    str(ROOT / "fresh_reset_job.py"),
                    "--root",
                    str(ROOT),
                    "--out",
                    str(out),
                    "--seed",
                    str(seed),
                ],
                log,
                7200,
            )
    except subprocess.TimeoutExpired:
        code = -1
    finally:
        out.mkdir(exist_ok=True)
        (out / "controller.log").write_bytes(logpath.read_bytes())
        (out / "controller.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "exit_code": code,
                    "seconds": time.monotonic() - started,
                    "bundle_sha256": BUNDLE_SHA,
                }
            )
        )
        (out / "output-manifest.json").write_text(
            json.dumps(
                {
                    str(p.relative_to(out)): sha(p)
                    for p in out.rglob("*")
                    if p.is_file() and p.name != "output-manifest.json"
                }
            )
        )
        export(out)
    if code:
        raise RuntimeError("Pair failed; no continuation authorized by incomplete pair")
    print("PAIR_COMPLETE", seed, flush=True)


if not Path("/content").is_dir():
    raise RuntimeError("Colab only; no local GPU")
if os.environ["SOKOBAN_STAGE"] == "setup":
    setup()
else:
    pair()
