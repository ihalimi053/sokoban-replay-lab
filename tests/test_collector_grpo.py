"""Exact charged token budgets, no singleton advantages, and paired start distributions."""

import json
import random
from pathlib import Path

import pytest

from sokoban.collector_grpo import member_token_limit, select_start, validate_config, validate_state
from sokoban.grpo_fit import advantages
from sokoban.policies import ScriptedPolicy
from sokoban.rollout import RolloutConfig, rollout, verify_trajectory


def config() -> dict:
    return json.loads(Path("configs/collector-50501-initial_group2.json").read_text())


def test_exact_token_budget_random_lengths_and_tail_never_optimized() -> None:
    tail_cases = 0
    for seed in range(200):
        rng = random.Random(seed)
        used = calls = groups = 0
        tail = 0
        while used < 512:
            remaining = 512 - used
            limit = member_token_limit(remaining)
            if remaining == 1:
                used += 1
                calls += 1
                tail = 1
                continue  # No advantages/update on a singleton budget tail.
            members = [rng.randint(1, limit) for _ in range(2)]
            used += sum(members)
            calls += 2
            groups += 1
            assert used <= 512
        assert used == 512 and calls == 2 * groups + tail and calls <= 512
        tail_cases += tail
    assert tail_cases > 0
    with pytest.raises(ValueError):
        member_token_limit(0)
    with pytest.raises(ValueError):
        member_token_limit(True)
    assert member_token_limit(3) == 1 and member_token_limit(100) == 48
    with pytest.raises(ValueError):
        advantages([0.99])


def test_single_generated_action_without_eos_is_charged_and_replayable() -> None:
    board = "######\n#@ $.#\n######"
    t = rollout(
        board, ScriptedPolicy(["R"]), RolloutConfig(action_budget=12, output_token_budget=1)
    )
    assert t.output_tokens == 1 and t.truncated and not t.solved
    assert t.stop_reason == "output_token_budget"
    g = t.turns[0].generation
    assert g.model_token_mask == tuple([0] * len(g.prompt_ids) + [1])
    verify_trajectory(t.to_json())


def test_configuration_and_checkpoint_counters_fail_closed() -> None:
    c = config()
    validate_config(c)
    for key, val in [("generated_token_budget", 513), ("max_seconds", 601), ("arm", "group4")]:
        with pytest.raises(ValueError):
            validate_config({**c, key: val})
    state = {
        "groups": 8,
        "updates": 3,
        "zero_variance": 5,
        "rollouts": 16,
        "generated_tokens": 511,
        "tail_count": 0,
        "resumed": True,
        "population_sha256": c["populations_sha256"],
        "arm": c["arm"],
        "seed": c["seed"],
    }
    validate_state(state, c)
    validate_state({**state, "generated_tokens": 512, "tail_count": 1, "rollouts": 17}, c)
    for change in [
        {"generated_tokens": 513},
        {"tail_count": 1},
        {"rollouts": 15},
        {"seed": 50502},
        {"population_sha256": "wrong"},
        {"updates": 2},
    ]:
        with pytest.raises(ValueError):
            validate_state({**state, **change}, c)


def test_full_balanced_strata_and_common_sampling_are_not_outcome_filtered() -> None:
    base = {
        "origin": "parent",
        "family": "family",
        "split": "train",
        "board": "board",
        "state_sha256": "state",
        "prefix": "",
        "stratum": "initial",
    }
    pool = {"initial": [dict(base) for _ in range(116)]}
    for distance in (1, 2, 3, 4):
        pool[str(distance)] = [{**base, "prefix": "R", "stratum": str(distance)} for _ in range(5)]
    starts = [select_start(pool, "intermediate_group2", 50501, i) for i in range(20)]
    assert [s["stratum"] for s in starts] == list("1234") * 5
    assert all(s["conditional_entry_probability"] == 1 / s["population_size"] for s in starts)
    assert all(s["mixture_entry_probability"] == 0.25 / s["population_size"] for s in starts)
    assert all(s["split"] == "train" and s["prefix"] for s in starts)
    initial = select_start(pool, "initial_group2", 50501, 0)
    assert initial["prefix"] == "" and initial["population_size"] == 116


def test_orchestrator_requires_every_unique_paired_case_and_disjoint_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import runpy

    repository = Path.cwd()
    monkeypatch.syspath_prepend(str(repository / "scripts"))
    function = runpy.run_path(str(repository / "scripts/run_collector_pairs.py"))["validate_cases"]
    (tmp_path / "configs").mkdir()
    for path in (repository / "configs").glob("collector-*.json"):
        (tmp_path / "configs" / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    cases = []
    for seed in (50501, 50502, 50503):
        for arm in ("initial_group2", "intermediate_group2"):
            name = f"{seed}-{arm}"
            cases.append(
                {
                    "name": name,
                    "config": f"configs/collector-{name}.json",
                    "output": str(tmp_path / f"seed-{seed}" / arm / "run"),
                    "validation": str(tmp_path / f"seed-{seed}" / arm / "validation"),
                    "checkpoint_root": f"checkpoints/sokoban-qwen05b-collector-{name}",
                }
            )
    plan = {"output_root": str(tmp_path), "cases": cases}
    function(plan)
    with pytest.raises(ValueError):
        function({**plan, "cases": cases[:-1] + [cases[0]]})
    with pytest.raises(ValueError):
        function({**plan, "cases": [{**cases[0], "output": cases[1]["output"]}] + cases[1:]})
    Path(cases[0]["output"]).mkdir(parents=True)
    with pytest.raises(ValueError):
        function(plan)
