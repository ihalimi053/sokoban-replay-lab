"""Bundle the audited validation histories and local artwork for offline viewing."""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sokoban import replay

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "replay"
RUN = ROOT / "results/puffer-tune-v1"
SEEDS = (20261202, 20261203, 20261204)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(records):
    """Retain every frame including identical boards after blocked actions."""
    levels = {}
    for seed in SEEDS:
        seen = set()
        for row in records[seed]:
            start = row["initial"]
            history = row["history"]
            if start in seen or (seed != SEEDS[0] and start not in levels):
                raise ValueError("Duplicate or unmatched board")
            seen.add(start)
            if (
                row["max_steps"] != 40
                or not history
                or len(history) != len(row["actions"])
                or not (history[-1]["solved"] or history[-1]["truncated"])
            ):
                raise ValueError("Incomplete episode")
            run = dict(
                actions="".join(row["actions"]),
                frames=[h["board"] for h in history],
                events=[h["result"] for h in history],
                solved=history[-1]["solved"],
            )
            levels.setdefault(start, []).append(run)
        if seen != set(levels):
            raise ValueError("Missing board")
    return [{"board": board, "runs": runs} for board, runs in levels.items()]


def from_results():
    """Optionally compare with the original run files when those are available."""
    receipt = RUN / "receipt.json"
    if digest(receipt) != json.loads((RUN / "manifest.json").read_text())["receipt_sha256"]:
        raise ValueError("Receipt changed")
    files = json.loads(receipt.read_text())["sha256"]
    records = {}
    for seed in SEEDS:
        path = RUN / f"colab/out/{seed}-tuned-ppo.jsonl"
        if digest(path) != files[str(path.relative_to(ROOT))]:
            raise ValueError("Replay source changed")
        records[seed] = [json.loads(line) for line in path.read_text().splitlines()]
    return checked_archive(records)


def recorded_games():
    """Recover the recorded transitions from public starts and action strings."""
    records = {seed: [] for seed in SEEDS}
    for row in json.loads((SITE / "moves.json").read_text()):
        for seed, moves in zip(SEEDS, row["moves"], strict=True):
            if not moves or set(moves) - set("UDLR"):
                raise ValueError("Invalid action sequence")
            game = replay(row["board"], moves, max_steps=40)
            records[seed].append(json.loads(game.to_json()))
    return records


def checked_archive(records):
    levels = pack(records)
    if len(levels) != 40 or sum(r["solved"] for level in levels for r in level["runs"]) != 98:
        raise ValueError("Unexpected validation coverage")
    return {"seeds": SEEDS, "levels": levels}


def archive():
    return checked_archive(recorded_games())


def render(*, verify_results=False):
    data = archive()
    if verify_results and from_results() != data:
        raise ValueError("Reconstructed games differ from the recorded histories")
    src = SITE / "src"
    page = (src / "page.html").read_text()
    css = (src / "style.css").read_text()
    for font in ("manrope", "space-grotesk"):
        encoded = base64.b64encode((SITE / f"fonts/{font}.woff2").read_bytes()).decode()
        css = css.replace(f"{font}.woff2", f"data:font/woff2;base64,{encoded}")
        license_text = (SITE / f"fonts/{font}-LICENSE.txt").read_text()
        css += "\n/* " + license_text + " */"
    page = page.replace("/*STYLE*/", css)
    for part in ("art", "viewer"):
        page = page.replace(f"/*{part.upper()}*/", (src / f"{part}.js").read_text())
    return page.replace("/*ARCHIVE*/", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-results",
        action="store_true",
        help="also compare against local receipt-checked Colab histories",
    )
    args = parser.parse_args()
    target = ROOT / "index.html"
    target.write_text(render(verify_results=args.verify_results))
    print(target, digest(target))
