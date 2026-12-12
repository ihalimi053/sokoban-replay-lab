"""Run with the torch interpreter and the extracted job directory on PYTHONPATH."""

import numpy as np
from job import Batch, N, demos, encode

board = "#####\n#@$.#\n#####"
env = Batch([board])
env.async_reset(12)
initial = env.recv()[0].copy()
assert np.array_equal(initial[0], encode(board))
env.send(np.full(N, 3))
obs, reward, solved, timeout, *_ = env.recv()
assert solved.all() and not timeout.any() and np.allclose(reward, 0.99)
assert np.array_equal(initial, obs)
for _ in range(40):
    env.send(np.full(N, 2))
obs, reward, solved, timeout, *_ = env.recv()
assert timeout.all() and not solved.any() and np.allclose(reward, -0.06)
assert np.array_equal(initial, obs)
x, y = demos([(board, "R")])
for sample, action in zip(x, y, strict=True):
    dy, dx = ((-1, 0), (1, 0), (0, -1), (0, 1))[action]
    assert sample[1, 5 + dy, 5 + dx] and sample[2, 5 + 2 * dy, 5 + 2 * dx]
assert encode("#####\n# +*#\n# $ #\n#####")[2, 5, 5] == 1
env.close()
print("PufferEnv reset, solve, timeout, rewards, overlays and eight teacher symmetries passed")
