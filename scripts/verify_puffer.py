"""Regenerate greedy actions with downloaded weights in a separate CPU process."""

import json
import sys
from pathlib import Path

import torch
from job import MOVES, SEEDS, encode, model

from sokoban import Game

torch.set_num_threads(1)
folder = Path(sys.argv[1])
for seed in SEEDS:
    for arm in ("bc", "ppo"):
        stem = folder / f"{seed}-{arm}"
        net = model()
        net.load_state_dict(
            torch.load(stem.with_suffix(".pt"), map_location="cpu", weights_only=True)
        )
        episodes = stem.with_suffix(".jsonl").read_text().splitlines()
        if len(episodes) != 40:
            raise ValueError("Incomplete evaluation")
        with torch.inference_mode():
            for line in episodes:
                record = json.loads(line)
                g = Game(record["initial"], 40)
                for action in record["actions"]:
                    scores = net(torch.from_numpy(encode(g.observe().board))[None])[0, :4]
                    if not scores.isfinite().all() or MOVES[scores.argmax()] != action:
                        raise ValueError("Greedy action mismatch")
                    g.step(action)
                if g.to_json() != line or not (g.observe().solved or g.observe().truncated):
                    raise ValueError("Replay mismatch")
        print(
            seed,
            arm,
            len(episodes),
            "exact",
            sum(p.numel() for p in net.parameters()),
            "parameters",
        )
