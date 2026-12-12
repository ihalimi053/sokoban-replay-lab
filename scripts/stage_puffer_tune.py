"""Stage Protein locally, or a locked retrain for the existing Colab controller."""

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from stage_puffer import PUFFER, ROOT, levels

DATA = Path("data/generated/puffer-tune-v1")
RUN = Path("results/puffer-tune-v1")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(path, selection=None):
    source = ROOT / "puffer.tar.gz"
    if sha(source) != PUFFER:
        raise ValueError("Unexpected PufferLib source")
    label = "search" if selection is None else "final"
    data = DATA / f"{label}.json"
    with (
        zipfile.ZipFile(ROOT / "job.zip") as old,
        zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z,
    ):
        if json.loads(old.read("levels.json")) != levels(
            Path("data/generated/cpu-v1/levels.jsonl")
        ):
            raise ValueError("Corpus mismatch")
        for name in old.namelist():
            if name.endswith(".py") and name != "job.py":
                z.writestr(name, old.read(name))
        with tarfile.open(source) as tar:
            for module in ("emulation", "vector", "sweep"):
                name = f"pufferlib/{module}.py"
                z.writestr(name, tar.extractfile(f"pufferlib-3.0.0/{name}").read())
        for name in ("puffer_job.py", "puffer_speed.py", "puffer_tune.py"):
            z.write(Path("scripts") / name, name)
        z.write(data, data.name)
        if selection is not None:
            z.write(selection, "selected.json")
            z.writestr(
                "job.py",
                """import sys
import puffer_tune
if __name__ == "__main__":
    sys.argv.append("final")
    puffer_tune.main()
""",
            )
    print(label, sha(path), sha(data), flush=True)


def launch(bundle, result):
    # Reuse v1's verified upload/download and finally-stop path without
    # overwriting its inputs. Its stricter 600s ceiling is inside our cap.
    with tempfile.TemporaryDirectory() as tmp:
        here = Path(tmp) / ROOT
        here.mkdir(parents=True)
        (here / "job.zip").symlink_to(bundle.resolve())
        subprocess.run(
            [sys.executable, str(Path("scripts/run_puffer_colab.py").resolve()), str(result)],
            cwd=tmp,
            check=True,
        )


def main():
    mode = sys.argv[1]
    if mode == "prepare":
        dest = Path(sys.argv[2])
        build(DATA / "search.zip")
        zipfile.ZipFile(DATA / "search.zip").extractall(dest)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--target",
                str(dest),
                "--no-deps",
                "pyro-ppl==1.9.1",
                "pyro-api==0.1.2",
                "opt-einsum==3.4.0",
            ],
            check=True,
        )
    elif mode == "colab":
        result = Path(sys.argv[2]).resolve()
        locked = Path(sys.argv[3])
        audit = json.loads((RUN / "search-audit.json").read_text())
        if (
            sha(locked) != audit["selected_sha256"]
            or json.loads(locked.read_text()) != audit["selected"]
        ):
            raise ValueError("Selection is not the audited winner")
        bundle = DATA / "retrain.zip"
        build(bundle, locked)
        launch(bundle, result)
    else:
        raise ValueError("Expected prepare or colab")


if __name__ == "__main__":
    main()
