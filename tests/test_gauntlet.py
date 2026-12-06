"""Tests for 50 diverse opponent archetypes and Countermove-upgraded search."""

from __future__ import annotations

from agentwars.core.opponents import build_50_opponents, build_elite_50_opponents
from scripts.gauntlet_50 import run_gauntlet


def test_50_unique_opponents_exist():
    opps = build_50_opponents()
    assert len(opps) == 50
    assert len({o.name for o in opps}) == 50

    elite = build_elite_50_opponents()
    assert len(elite) == 50
    assert len({o.name for o in elite}) == 50


def test_champion_dominates_50_opponents_on_live3(tmp_path):
    res = run_gauntlet(
        game="live3",
        rounds=2,
        games_per_bot=2,
        time_limit=0.06,
        memory_path=str(tmp_path / "gauntlet_mem.json"),
    )
    assert res["win_rate"] >= 0.75
    assert res["learned_states"] > 0


def test_champion_dominates_elite_50_on_connect4(tmp_path):
    res = run_gauntlet(
        game="connect4",
        rounds=1,
        games_per_bot=2,
        time_limit=0.06,
        memory_path=str(tmp_path / "elite_c4.json"),
        elite=True,
    )
    assert res["win_rate"] >= 0.55
