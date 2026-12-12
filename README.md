# Sokoban Replay Lab

Watch a PufferLib agent push crates through 40 Sokoban puzzles. Switch between three training seeds on the same board to see where their moves diverge.

[Open Replay Lab](https://ihalimi053.github.io/sokoban-replay-lab/) · [Play from level 01](https://ihalimi053.github.io/sokoban-replay-lab/#level=1&seed=1&move=0) · [GitHub](https://github.com/ihalimi053/sokoban-replay-lab)

![Sokoban Replay Lab showing the agent, crates, move sequence and outcomes for all 40 levels](assets/replay.png)

## Try a replay

Start with **Level 26**. Seed 1 places both crates on their goals in eight moves. Seeds 2 and 3 each use all 40 moves and time out.

- Press **Play** or **K**. Use **←** and **→** to inspect one move at a time.
- Choose **1**, **2** or **3** to change seeds. The marks under each level give the three outcomes in that order.
- Turn on **Path** to see the route so far. A gold underline marks a push. Red arrows show blocked moves, which count toward the limit.
- To see every attempt in order, choose level 01, seed 1, enable **Auto-next** and press **Play**.
- Bookmark a move to return to that exact position. Press **?** for all shortcuts.

## What was recorded

Each of three independently trained policies used imitation learning and proximal policy optimization (PPO). They attempted the same 40 validation puzzles with a limit of 40 actions per attempt. A puzzle is solved when every crate is on a goal.

| Training seed | Solved | Timed out |
| --- | ---: | ---: |
| 20261202 | 32 | 8 |
| 20261203 | 34 | 6 |
| 20261204 | 32 | 8 |
| **Total** | **98** | **22** |

These are recorded validation results. There are 120 attempts across 40 distinct puzzles. The viewer preserves all 1,494 moves, including 135 blocked moves.

## Run offline

Download `index.html` and open it in a modern browser. Everything needed for playback is embedded in the file. There is no install step, server, network dependency or live inference.

The JavaScript in `index.html` draws original pixel art on a canvas and animates transitions between recorded board states. The file includes Manrope and Space Grotesk with their SIL Open Font License notices. The image in `assets/` is a screenshot for this README. The empty `.nojekyll` file lets GitHub Pages serve the static files directly.

## Build and test the source

Use Python 3.12 in a fresh environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements-dev.txt
python -m pip install --no-build-isolation --no-deps -e .
python scripts/build_replay.py
python -m pytest -q
python -m ruff check .
python -m mypy src
```

The builder reconstructs the board after every action in [replay/moves.json](replay/moves.json) using the same engine as the terminal game. It combines those frames, the [viewer source](replay/src) and the local fonts into `index.html`. Tests check every frame and event against the original recording digest and check that the deployed file matches a fresh build.

To play the introduction in a terminal, run `python -m sokoban examples/intro.txt`. Enter `R` twice to solve it, then `quit`.

## Find the training code

| Component | Starting point |
| --- | --- |
| Game rules, solver and level generation | [Engine](src/sokoban/engine.py), [solver](src/sokoban/solver.py), [corpus](src/sokoban/corpus.py) |
| PufferLib environment, imitation learning and PPO | [Training job](scripts/puffer_job.py) |
| Hyperparameter and throughput tuning | [Protein](scripts/puffer_tune.py), [vector.autotune](scripts/puffer_speed.py) |
| Colab staging, training and replay | [Prepare](scripts/stage_puffer.py), [run](scripts/run_puffer_colab.py), [tune and verify](scripts/puffer_cloud.py) |
| LLM baseline, SFT and GRPO | [Policy](src/sokoban/hf_policy.py), [SFT](src/sokoban/sft_train.py), [GRPO](src/sokoban/grpo_pilot.py) |
| Evaluation and tests | [Evaluation](src/sokoban/evaluate.py), [PufferLib checks](scripts/audit_puffer_tune.py), [test suite](tests) |

The CPU checks and replay build work from a clean checkout. Training is separate. The Colab runners expect an authenticated `colab` executable on the path. The LLM training scripts use a separate PyTorch environment. Set `SOKOBAN_TORCH_PYTHON` to the absolute path of its interpreter for the bounded local runners. Jobs that depend on earlier checkpoints, generated datasets or review records require those inputs separately. The repository includes no model weights, private run logs or held-out test boards.
