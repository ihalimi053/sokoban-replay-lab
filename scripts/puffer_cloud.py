"""Colab-only profiling, Protein search and independent replay work."""

import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from stage_puffer_tune import DATA, RUN, build, launch, sha


def install():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            "vendor",
            "--no-deps",
            "pyro-ppl==1.9.1",
            "pyro-api==0.1.2",
            "opt-einsum==3.4.0",
        ],
        check=True,
    )
    sys.path.insert(0, str(Path("vendor").resolve()))


def remote_search():
    # Dependency installation and all ML computation stay in the runtime.
    install()
    import puffer_tune
    from audit_puffer_tune import verify_search
    from puffer_speed import profile

    data = json.loads(Path("search.json").read_text())
    speed = profile([b for b, _ in data["train"]])
    RUN.mkdir(parents=True)
    DATA.mkdir(parents=True)
    shutil.copy("search.json", DATA / "search.json")
    Path("speed.json").write_text(json.dumps(speed, indent=2))
    shutil.copy("speed.json", RUN / "speed.json")
    sys.argv[1:] = ["search"]
    puffer_tune.main()
    output = Path("out")
    audit = verify_search(output, data)
    shutil.copy("speed.json", output / "speed.json")
    (output / "search-audit.json").write_text(json.dumps(audit, indent=2))


def remote_verify():
    import numpy as np
    import torch
    from audit_puffer_tune import compare, load, verify_data, verify_search
    from puffer_job import MOVES, SEEDS, encode, model

    from sokoban import Game

    torch.set_num_threads(1)
    output = Path("out")
    output.mkdir()
    search, final = load(DATA / "search.json"), load(DATA / "final.json")
    verify_data(search, final)
    decision = verify_search(RUN / "search", search)
    if decision != load(RUN / "search-audit.json"):
        raise ValueError("Local and cloud search audits differ")
    folder = RUN / "colab/out"
    result = compare(folder, final, decision["selected"])
    reproduced = {}
    with torch.inference_mode():
        for key in result["results"]:
            if key.startswith("v1-"):
                continue
            for seed in SEEDS:
                name = f"{seed}-{key}"
                path = folder / f"{name}.pt"
                net = model()
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                episodes = (folder / f"{name}.jsonl").read_text().splitlines()
                for line in episodes:
                    record = json.loads(line)
                    game = Game(record["initial"], 40)
                    for action in record["actions"]:
                        obs = torch.from_numpy(encode(game.observe().board))[None]
                        scores = net(obs)[0, :4]
                        if not scores.isfinite().all() or MOVES[scores.argmax()] != action:
                            raise ValueError(f"Policy mismatch in {name}")
                        game.step(action)
                    if game.to_json() != line:
                        raise ValueError(f"Replay mismatch in {name}")
                reproduced[name] = dict(sha256=sha(path), episodes=len(episodes))
    summary = dict(
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        search_steps=decision["steps"],
        search_episodes=decision["episodes"],
        final_steps=len(result["training"]) * 3 * 32 * 1024,
        checkpoints=reproduced,
    )
    (output / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "verification.json").write_text(json.dumps(summary, indent=2))


def package(path, mode):
    if mode not in ("search", "verify"):
        raise ValueError("Choose search or verify")
    build(path)
    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as z:
        for name in (
            "stage_puffer",
            "stage_puffer_tune",
            "puffer_cloud",
            "audit_puffer_tune",
            "analyze_puffer",
        ):
            z.write(f"scripts/{name}.py", f"{name}.py")
        for name in ("corpus", "solver"):
            z.write(f"src/sokoban/{name}.py", f"sokoban/{name}.py")
        z.writestr(
            "job.py",
            f"from puffer_cloud import remote_{mode}\n"
            f"if __name__ == '__main__':\n    remote_{mode}()\n",
        )
        if mode == "verify":
            for f in [
                DATA / "search.json",
                DATA / "final.json",
                RUN / "speed.json",
                RUN / "search-audit.json",
            ]:
                z.write(f)
            for folder in (RUN / "search", RUN / "colab/out"):
                for f in folder.iterdir():
                    if f.suffix in {".json", ".npz", ".pt", ".jsonl"}:
                        z.write(f)
            for f in Path("results/puffer-v1/colab/out").glob("*.jsonl"):
                z.write(f)
    print("Colab job", mode, sha(path), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "job.zip"
        package(bundle, mode)
        launch(bundle, Path(sys.argv[2]).resolve())
