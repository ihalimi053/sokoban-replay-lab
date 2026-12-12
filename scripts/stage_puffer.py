"""Build a CPU-only bundle with unmodified PufferLib Python modules, no test levels."""

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path("data/generated/puffer-v1")
PUFFER = "7df3a3e3f5f894d78d2a1f5374097890aec01473183e748abefe4f3faa10eaa9"
CORPUS = "3abfc0c9e6d84d516820135c5f1a95d70bfdcc2b90d0eb8b265789a2ebf04a19"


def levels(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CORPUS:
        raise ValueError("Corpus changed")
    rows = [
        json.loads(line) for line in path.read_text().splitlines() if '"split": "test"' not in line
    ]
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    if (len(train), len(val)) != (160, 40) or len({r["family"] for r in rows}) != 200:
        raise ValueError("Split mismatch")
    return {
        "train": [[r["board"], r["solution"]] for r in train],
        "validation": [r["board"] for r in val],
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "puffer.tar.gz"
    if not source.exists():
        urlretrieve(
            "https://files.pythonhosted.org/packages/source/p/pufferlib/pufferlib-3.0.0.tar.gz",
            source,
        )
    if hashlib.sha256(source.read_bytes()).hexdigest() != PUFFER:
        raise ValueError("Wrong PufferLib archive")
    with tempfile.TemporaryDirectory() as tmp:
        package(source, Path(tmp) / "deps")


def package(source, deps):
    if not deps.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--target",
                str(deps),
                "--no-deps",
                "gym==0.26.2",
                "gymnasium==1.1.1",
                "cloudpickle==3.1.1",
                "farama-notifications==0.0.4",
                "gym-notices==0.0.8",
            ],
            check=True,
        )
    with zipfile.ZipFile(ROOT / "job.zip", "w", zipfile.ZIP_DEFLATED) as z:
        with tarfile.open(source) as tar:
            for name in ["__init__.py", "spaces.py", "pufferlib.py", "environments/__init__.py"]:
                z.writestr(
                    "pufferlib/" + name, tar.extractfile("pufferlib-3.0.0/pufferlib/" + name).read()
                )
        for f in deps.rglob("*.py"):
            z.write(f, f.relative_to(deps))
        for name in ["__init__.py", "engine.py", "reward.py"]:
            z.write("src/sokoban/" + name, "sokoban/" + name)
        z.write("scripts/puffer_job.py", "job.py")
        z.writestr("levels.json", json.dumps(levels(Path("data/generated/cpu-v1/levels.jsonl"))))
    print(hashlib.sha256((ROOT / "job.zip").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
