"""PufferLib Protein trial objective and locked three-seed Colab retrain."""

import hashlib
import json
import random
import resource
import sys
import time
from pathlib import Path

import gymnasium
import numpy as np
import psutil
import pufferlib
import torch
from puffer_job import MOVES, OUT, SEEDS, H, N, demos, encode, evaluate, model
from puffer_speed import close, make, profile
from torch import nn
from torch.distributions import Categorical

from sokoban import Game

SPACE = {
    "metric": "solves",
    "goal": "maximize",
    "lr": dict(distribution="log_normal", min=0.0008, max=0.004, mean=0.002, scale=0.75),
    "steps": dict(distribution="int_uniform", min=300, max=760, mean=460, scale=0.8),
    "mix": dict(distribution="uniform", min=0.0, max=0.94, mean=0.70, scale=0.75),
    "rl_lr": dict(distribution="log_normal", min=0.000015, max=0.00022, mean=0.00008, scale=0.8),
    "anchor": dict(distribution="log_normal", min=0.02, max=1.5, mean=0.35, scale=0.8),
}


def save(name, record):
    with (OUT / name).open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)


def examples(data):
    x, y = demos(data["train"])
    u, v = demos(data["extra"])
    return torch.cat([x, u]), torch.cat([y, v]), len(y)


def teacher_loss(net, pool, mix, size):
    x, y, cut = pool
    n = round(size * mix)
    idx = torch.cat([torch.randint(cut, (size - n,)), torch.randint(cut, len(y), (n,))])
    return nn.functional.cross_entropy(net(x[idx])[:, :4], y[idx])


def step(net, opt, loss, limit):
    if not loss.isfinite():
        raise ValueError("Nonfinite loss")
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), limit, error_if_nonfinite=True)
    opt.step()


def reinforce(net, env, cfg, pool, seed, updates, stem):
    opt = torch.optim.Adam(net.parameters(), lr=cfg["rl_lr"])
    env.async_reset(seed)
    obs = torch.tensor(env.recv()[0])
    stats = []
    traces = []
    for update in range(updates):
        batch = []
        with torch.no_grad():
            for _ in range(H):
                scores = net(obs)
                dist = Categorical(logits=scores[:, :4])
                act = dist.sample()
                env.send(act.numpy())
                x, r, t, tr, _, ids, masks = env.recv()
                if not masks.all() or not np.array_equal(ids, np.arange(N)):
                    raise ValueError("Misaligned transitions")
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
                carry = r[k] - v[k] + 0.99 * (~done[k]) * (nxt + 0.95 * carry)
                adv[k] = carry
                nxt = v[k]
            target = (adv + v).flatten()
            adv = (adv.flatten() - adv.mean()) / (adv.std() + 1e-8)
        metrics = []
        for _ in range(3):
            for idx in torch.randperm(H * N).split(256):
                scores = net(x.flatten(0, 1)[idx])
                d = Categorical(logits=scores[:, :4])
                delta = d.log_prob(a.flatten()[idx]) - old.flatten()[idx]
                ratio = delta.exp()
                entropy = d.entropy().mean()
                value = (scores[:, 4] - target[idx]).square().mean()
                policy = -torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                bc = teacher_loss(net, pool, cfg["mix"], 96)
                loss = policy + 0.5 * value - 0.01 * entropy + cfg["anchor"] * bc
                step(net, opt, loss, 0.5)
                metrics.append([(ratio - 1 - delta).mean().item(), entropy.item(), bc.item()])
        traces.append((a.numpy(), r.numpy(), done.numpy()))
        kl, entropy, ce = np.mean(metrics, axis=0)
        stats.append(
            dict(
                update=update,
                reward=r.mean().item(),
                sd=r.std().item(),
                solved=int((r > 0).sum()),
                episodes=int(done.sum()),
                blocked=int(
                    (
                        torch.isclose(r, torch.tensor(-0.06))
                        | torch.isclose(r, torch.tensor(-1.06))
                    ).sum()
                ),
                entropy=entropy,
                kl=kl,
                teacher_loss=ce,
            )
        )
    np.savez_compressed(
        OUT / f"{stem}-rollouts.npz",
        actions=np.concatenate([a for a, _, _ in traces]),
        rewards=np.concatenate([r for _, r, _ in traces]),
        done=np.concatenate([d for _, _, d in traces]),
    )
    return stats


@torch.no_grad()
def objective(net, boards, stem):
    actions = []
    for b in boards:
        game = Game(b, 40)
        o = game.observe()
        path = ""
        while not (o.solved or o.truncated):
            logits = net(torch.from_numpy(encode(o.board))[None])[0, :4]
            if not logits.isfinite().all():
                raise ValueError("Nonfinite action logits")
            path += MOVES[logits.argmax()]
            o = game.step(path[-1])
        if Game.from_json(game.to_json()).observe().solved != o.solved:
            raise ValueError("Replay failure")
        actions.append(dict(actions=path, solved=o.solved))
    save(f"{stem}-dev.json", actions)
    return sum(r["solved"] for r in actions)


def trial(data, pool, cfg, seed, workers, stem, updates, final=False):
    for key in ("lr", "steps", "mix", "rl_lr", "anchor"):
        if not SPACE[key]["min"] - 1e-12 <= cfg[key] <= SPACE[key]["max"] + 1e-12:
            raise ValueError(key)
    torch.manual_seed(seed)
    start = time.monotonic()
    net = model()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    for _ in range(cfg["steps"]):
        loss = teacher_loss(net, pool, cfg["mix"], 256)
        step(net, opt, loss, 1.0)
    duration = time.monotonic() - start
    if final:
        evaluate(net, data["boards"], f"{stem}-bc")
    tic = time.monotonic()
    env = make([b for b, _ in data["train"]], workers, seed)
    try:
        stats = reinforce(net, env, cfg, pool, seed, updates, stem)
    finally:
        close(env)
    rl_time = time.monotonic() - tic
    if final:
        evaluate(net, data["boards"], f"{stem}-ppo")
        solved = None
    else:
        solved = objective(net, data["boards"], stem)
    record = dict(
        seed=seed,
        cfg=cfg,
        stem=stem,
        workers=workers,
        bc_seconds=duration,
        ppo_seconds=rl_time,
        updates=stats,
        solved=solved,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save(f"{stem}.json", record)
    print(stem, solved, round(duration, 2), round(rl_time, 2), cfg, flush=True)
    return record


def search(data, pool, workers):
    import pyro
    from pufferlib.sweep import Protein

    print("pyro", pyro.__version__, flush=True)
    random.seed(82643)
    np.random.seed(82643)
    torch.manual_seed(82643)
    tuner = Protein(SPACE)
    history = []
    save("space.json", SPACE)
    for i in range(10):
        cfg, info = tuner.suggest({})
        if not np.isfinite(list(info.values())).all():
            raise ValueError("Nonfinite GP prediction")
        with torch.random.fork_rng(devices=[]):
            rec = trial(data, pool, cfg, 82644, workers, f"trial-{i}", 8)
        cost = rec["bc_seconds"] + rec["ppo_seconds"]
        tuner.observe(cfg, rec["solved"] / 40, cost)
        history.append(dict(trial=i, cfg=cfg, prediction=info, cost=cost, solved=rec["solved"]))
        save(f"suggestion-{i}.json", history[-1])
    leaders = sorted(history, key=lambda r: (-r["solved"], r["cost"], r["trial"]))[:3]
    for row in leaders:
        rec = trial(data, pool, row["cfg"], 82645, workers, f"confirm-{row['trial']}", 8)
        row["confirm"] = rec["solved"]
    best = min(leaders, key=lambda r: (-r["solved"] - r["confirm"], r["cost"], r["trial"]))
    save("selected.json", best)
    print("Locked", best, flush=True)


def main():
    torch.set_num_threads(1)
    mode = sys.argv[1]
    if mode not in ("search", "final", "smoke"):
        raise ValueError("Unknown mode")
    file = Path("final.json" if mode == "final" else "search.json")
    data = json.loads(file.read_text())
    OUT.mkdir()
    save(
        "versions.json",
        dict(
            python=sys.version,
            numpy=np.__version__,
            torch=torch.__version__,
            gymnasium=gymnasium.__version__,
            pufferlib=pufferlib.__version__,
            psutil=psutil.__version__,
            data_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        ),
    )
    if mode == "final":
        speed = profile([b for b, _ in data["train"]])
        save("speed.json", speed)
    else:
        speed = json.loads(Path("speed.json").read_text())
    workers = speed["workers"]
    pool = examples(data)
    if mode == "search":
        search(data, pool, workers)
    elif mode == "smoke":
        cfg = {k: v["mean"] for k, v in SPACE.items() if isinstance(v, dict)}
        trial(data, pool, cfg, 82640, workers, "pilot", 2)
    else:
        winner = json.loads(Path("selected.json").read_text())
        save("selected.json", winner)
        for seed in SEEDS:
            arms = ["tuned", "original-data"]
            if winner["trial"] != 0:
                arms.append("center")
            for arm in arms:
                cfg = winner["cfg"].copy()
                if arm == "original-data":
                    cfg["mix"] = 0.0
                if arm == "center":
                    cfg = {k: v["mean"] for k, v in SPACE.items() if isinstance(v, dict)}
                trial(data, pool, cfg, seed, workers, f"{seed}-{arm}", 32, final=True)


if __name__ == "__main__":
    main()
