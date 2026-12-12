"""Profile four synchronous 8-game shards and verify order against native play."""

import contextlib
import io
import json
import statistics
import time
from functools import partial

import gymnasium as gym
import numpy as np
import psutil
import pufferlib
import pufferlib.vector as vector
from puffer_job import Batch, N


class Shard(Batch):
    def __init__(self, boards, buf=None, seed=0, stream=None, size=N // 4):
        self.boards = boards
        self.num_agents = size
        self.single_observation_space = gym.spaces.Box(0, 1, (3, 11, 11), np.float32)
        self.single_action_space = gym.spaces.Discrete(4)
        pufferlib.PufferEnv.__init__(self, buf)
        self.single_action_space.seed(seed)
        self.stream = stream

    def reset(self, seed=None):
        # PufferLib offsets seeds differently for nested serial workers.
        self.rng = np.random.default_rng(seed if self.stream is None else self.stream)
        self.games = [None] * self.num_agents
        for buf in (self.rewards, self.terminals, self.truncations):
            buf.fill(0)
        for i in range(self.num_agents):
            self.start(i)
        return self.observations, []


def make(boards, workers, seed):
    if workers == 0:
        return Batch(boards)
    factories = [partial(Shard, boards, stream=seed + i) for i in range(4)]
    if workers == 1:
        return vector.make(
            factories,
            env_args=[()] * 4,
            env_kwargs=[{} for _ in factories],
            num_envs=4,
            backend=vector.Serial,
        )
    return vector.make(
        factories,
        env_args=[()] * 4,
        env_kwargs=[{} for _ in factories],
        num_envs=4,
        batch_size=4,
        num_workers=workers,
        backend=vector.Multiprocessing,
    )


def close(env):
    env.close()
    for process in getattr(env, "processes", []):
        process.join(5)
        if process.is_alive():
            raise RuntimeError("Vector worker failed to close")


def profile(boards):
    # The upstream profiler returns text. Retime its synchronous layouts with
    # identical action sequences and include the original 32-game native batch.
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        vector.autotune(
            partial(Shard, boards), batch_size=4, max_envs=4, time_per_test=1, max_env_ram_gb=1
        )
    print(capture.getvalue(), flush=True)
    seed = 82642
    actions = np.random.default_rng(seed).integers(4, size=(240, N), dtype=np.int32)
    rates = {}
    for workers in [0, 1, 2, 4]:
        if workers > psutil.cpu_count(logical=False):
            continue
        env = make(boards, workers, seed)
        reference = (
            [Shard(boards, stream=seed + i) for i in range(4)] if workers else [Batch(boards)]
        )
        try:
            env.async_reset(seed)
            for game in reference:
                game.async_reset(seed)
            for a in actions[:90]:
                got = env.recv()
                expected = [e.recv() for e in reference]
                if not np.array_equal(got[5], np.arange(N)) or not got[6].all():
                    raise ValueError("Agent order or masks changed")
                for j in range(4):
                    if not np.array_equal(got[j], np.concatenate([row[j] for row in expected])):
                        raise ValueError("Synchronous transition mismatch")
                env.send(a)
                for game, part in zip(reference, np.split(a, len(reference)), strict=True):
                    game.send(part)
            env.recv()
            rates[workers] = []
            for _ in range(3):
                start = time.monotonic()
                for a in actions:
                    env.send(a)
                    env.recv()
                rates[workers].append(len(actions) * N / (time.monotonic() - start))
        finally:
            close(env)
    choice = max(rates, key=lambda w: statistics.median(rates[w]))
    return dict(workers=choice, rates=rates, autotune=capture.getvalue())


if __name__ == "__main__":
    from pathlib import Path

    data = json.loads(Path("search.json").read_text())
    result = profile([b for b, _ in data["train"]])
    Path("speed.json").write_text(json.dumps(result, indent=2))
    print(result["workers"], result["rates"])
