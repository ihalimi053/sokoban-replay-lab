"""PufferLib native batched Sokoban, demonstration warm start and clipped PPO."""

import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pufferlib
import torch
from torch import nn
from torch.distributions import Categorical

from sokoban import Game
from sokoban.reward import RewardAdapter

MOVES = "UDLR"
N, H, BUDGET = 32, 32, 40
SEEDS = (20261202, 20261203, 20261204)
OUT = Path("out")


def encode(board):
    # Center the player. Radius five covers the entire enclosed 7x7 board.
    rows = board.splitlines()
    y, x = divmod(next(i for i, c in enumerate("".join(rows)) if c in "@+"), len(rows[0]))
    a = np.zeros((3, 11, 11), np.float32)
    a[0] = 1
    for j, row in enumerate(rows):
        for i, c in enumerate(row):
            a[:, 5 + j - y, 5 + i - x] = (c == "#", c in "$*", c in ".+*")
    return a


class Batch(pufferlib.PufferEnv):
    def __init__(self, boards):
        self.boards = boards
        self.num_agents = N
        self.single_observation_space = gym.spaces.Box(0, 1, (3, 11, 11), np.float32)
        self.single_action_space = gym.spaces.Discrete(4)
        super().__init__()

    def start(self, i):
        b = self.boards[self.rng.integers(len(self.boards))]
        self.games[i] = RewardAdapter(b, BUDGET)
        self.observations[i] = encode(b)

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.games = [None] * N
        for buf in (self.rewards, self.terminals, self.truncations):
            buf.fill(0)
        for i in range(N):
            self.start(i)
        return self.observations, []

    def step(self, actions):
        infos = []
        for i, action in enumerate(actions):
            s = self.games[i].step(MOVES[action])
            o = s.observation
            self.rewards[i] = s.reward
            self.terminals[i] = o.solved
            self.truncations[i] = o.truncated
            if o.solved or o.truncated:
                infos.append({"solved": o.solved})
                self.start(i)
            else:
                self.observations[i] = encode(o.board)
        return self.observations, self.rewards, self.terminals, self.truncations, infos

    def close(self):
        self.games = []


def demos(train):
    xs, ys = [], []
    for board, path in train:
        g = Game(board, BUDGET)
        for move in path:
            x = encode(g.observe().board)
            a = MOVES.index(move)
            for _ in range(4):
                xs.extend([x, x[:, :, ::-1]])
                ys.extend([a, (0, 1, 3, 2)[a]])
                x = np.rot90(x, axes=(1, 2))
                a = (2, 3, 1, 0)[a]
            g.step(move)
        if not g.observe().solved:
            raise ValueError("Teacher replay failed")
    return torch.tensor(np.stack(xs)), torch.tensor(ys)


def model():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(800, 64),
        nn.ReLU(),
        nn.Linear(64, 5),
    )


@torch.no_grad()
def evaluate(net, boards, stem):
    torch.save(net.state_dict(), OUT / f"{stem}.pt")
    restored = model()
    restored.load_state_dict(torch.load(OUT / f"{stem}.pt", weights_only=True))
    if not all(
        torch.equal(a, b) for a, b in zip(net.parameters(), restored.parameters(), strict=True)
    ):
        raise ValueError("Checkpoint mismatch")
    with (OUT / f"{stem}.jsonl").open("x") as f:
        for board in boards:
            game = Game(board, BUDGET)
            o = game.observe()
            while not (o.solved or o.truncated):
                scores = restored(torch.from_numpy(encode(o.board))[None])[0, :4]
                if not scores.isfinite().all():
                    raise ValueError("Nonfinite policy")
                o = game.step(MOVES[scores.argmax()])
            record = game.to_json()
            Game.from_json(record)
            print(record, file=f)


def ppo(net, env, seed, updates):
    opt = torch.optim.Adam(net.parameters(), lr=0.00015)
    env.async_reset(seed)
    obs = torch.tensor(env.recv()[0])
    rewards = []
    for update in range(updates):
        batch = []
        with torch.no_grad():
            for _ in range(H):
                scores = net(obs)
                dist = Categorical(logits=scores[:, :4])
                act = dist.sample()
                env.send(act.numpy())
                x, r, t, tr, *_ = env.recv()
                batch.append(
                    (
                        obs,
                        act,
                        dist.log_prob(act),
                        scores[:, 4],
                        torch.tensor(r),
                        torch.tensor(t | tr),
                    )
                )
                obs = torch.tensor(x)
            x, a, old, v, r, done = map(torch.stack, zip(*batch, strict=True))
            adv = torch.empty_like(v)
            carry = 0
            nxt = net(obs)[:, 4]
            for k in reversed(range(H)):
                # Both terminal and finite-horizon timeout cut the return.
                carry = r[k] - v[k] + 0.99 * (~done[k]) * (nxt + 0.95 * carry)
                adv[k] = carry
                nxt = v[k]
            target = (adv + v).flatten()
            adv = (adv.flatten() - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(3):
            for idx in torch.randperm(H * N).split(256):
                scores = net(x.flatten(0, 1)[idx])
                d = Categorical(logits=scores[:, :4])
                delta = d.log_prob(a.flatten()[idx]) - old.flatten()[idx]
                ratio = delta.exp()
                entropy = d.entropy().mean()
                loss = -torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                loss = loss + 0.5 * (scores[:, 4] - target[idx]).square().mean() - 0.01 * entropy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
                opt.step()
        rewards.append(
            dict(
                update=update,
                reward=float(r.mean()),
                sd=float(r.std()),
                episodes=int(done.sum()),
                solved=int((r > 0).sum()),
                blocked=int(((r < -0.05) & (r > -0.1)).sum()),
                entropy=entropy.item(),
                kl=(ratio - 1 - delta).mean().item(),
            )
        )
    env.close()
    return rewards


def main():
    torch.set_num_threads(1)
    smoke = "--smoke" in sys.argv
    data = json.loads(Path("levels.json").read_text())
    train = data["train"]
    val = [train[0][0]] if smoke else data["validation"]
    OUT.mkdir()
    x, y = demos(train)
    print(
        sys.version,
        torch.__version__,
        np.__version__,
        pufferlib.__version__,
        gym.__version__,
        len(y),
        flush=True,
    )
    for seed in SEEDS[:1] if smoke else SEEDS:
        torch.manual_seed(seed)
        net = model()
        opt = torch.optim.Adam(net.parameters(), lr=0.002)
        start = time.monotonic()
        for _ in range(1 if smoke else 10):
            for idx in torch.randperm(len(y)).split(256):
                loss = nn.functional.cross_entropy(net(x[idx])[:, :4], y[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
        bc = time.monotonic() - start
        evaluate(net, val, f"{seed}-bc")
        start = time.monotonic()
        log = ppo(net, Batch([b for b, _ in train]), seed, 1 if smoke else 32)
        report = dict(
            seed=seed,
            bc_seconds=bc,
            ppo_seconds=time.monotonic() - start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            updates=log,
        )
        evaluate(net, val, f"{seed}-ppo")
        (OUT / f"{seed}.json").write_text(json.dumps(report, allow_nan=False))
        print(seed, bc, report["ppo_seconds"], flush=True)
    print(hashlib.sha256(Path("levels.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
