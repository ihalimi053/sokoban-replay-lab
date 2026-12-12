from sokoban.corpus import generate
from sokoban.engine import Game
from sokoban.evaluate import episode, summarize, wilson
from sokoban.solver import SearchBudget


def test_baselines_budget_replay_and_seed_stability():
    budget = SearchBudget(400, 800, 40)
    records, _ = generate(seed=7, train=0, validation=0, test=1, max_candidates=1000, budget=budget)
    record = records[0]
    random = episode(record, policy="random", seed=10, action_budget=40, search_budget=budget)
    repeated = episode(record, policy="random", seed=10, action_budget=40, search_budget=budget)
    assert random.actions == repeated.actions
    assert random.replay_json == repeated.replay_json
    assert random.attempted_moves <= 40
    assert Game.from_json(random.replay_json).observe().solved == random.solved
    solver = episode(
        record, policy="classical_search", seed=0, action_budget=40, search_budget=budget
    )
    assert solver.solved and solver.search_status == "solved" and solver.seed is None
    assert solver.attempted_moves <= 40
    report = summarize([solver, random])
    assert len([r for r in report if r["bucket"] == "all"]) == 2
    assert all(r["count"] == 1 for r in report)


def test_interval_contains_estimate_and_handles_endpoints():
    for wins, count in [(0, 1), (1, 1), (1, 2), (7, 10)]:
        lo, hi = wilson(wins, count)
        assert 0 <= lo <= wins / count <= hi <= 1
    assert wilson(0, 0) == (0, 1)
