"""Tests for CompetitionRunner SDK adapter and live runner scaffolding."""

from __future__ import annotations

import logging
import time

import pytest

from agentwars.core.base import BaseAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.sdk_adapter import CompetitionRunner
from scripts.run_live import get_required_config, load_env_file, run_dry_run


def _parse_connect4(raw):
    return ConnectKState(
        rows=6,
        cols=7,
        win_k=4,
        board=tuple(raw["board"]),
        heights=tuple(raw["heights"]),
        player=raw["player"],
    )


def test_competition_runner_never_crashes_and_learns(tmp_path, caplog):
    mem_path = str(tmp_path / "live.json")
    runner = CompetitionRunner(
        parser=_parse_connect4, memory_path=mem_path, time_limit=0.2
    )
    try:
        with caplog.at_level(logging.INFO, logger="agentwars.sdk"):
            runner.reset_match(my_player=1)
            raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
            move = runner.play(raw_state, valid_actions=[0, 1, 2, 3, 4, 5, 6])
            assert move in [0, 1, 2, 3, 4, 5, 6]
            runner.finish_match(winner=1)

        assert any("elapsed_ms=" in rec.message for rec in caplog.records)

        # Bad parser should safely fall back to valid_actions[0] instead of crashing
        bad_runner = CompetitionRunner(
            parser=lambda _: 1 / 0, memory_path=mem_path, time_limit=0.2
        )
        try:
            assert bad_runner.play(raw_state, valid_actions=[3, 4]) == 3
        finally:
            bad_runner.close()
    finally:
        runner.close()


class _HangingAgent(BaseAgent):
    name = "HangingAgent"

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        time.sleep(1.5)
        return valid_actions[-1]


def test_competition_runner_hard_timeout_fallback(tmp_path):
    mem_path = str(tmp_path / "timeout.json")
    runner = CompetitionRunner(
        parser=_parse_connect4,
        agent=_HangingAgent(),
        memory_path=mem_path,
        time_limit=0.05,
        hard_timeout_slack=0.05,
    )
    try:
        raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
        t0 = time.perf_counter()
        move = runner.play(raw_state, valid_actions=[2, 5])
        elapsed = time.perf_counter() - t0
        assert move == 2
        assert elapsed < 0.5
    finally:
        runner.close()


def test_env_loading_and_dry_run(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'AGENTWARS_API_TOKEN="secret-test-token"\n'
        "AGENTWARS_SERVER_URL=https://mock.agentwars.local\n"
        "AGENTWARS_TIME_LIMIT=3.4\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("AGENTWARS_API_TOKEN", raising=False)
    monkeypatch.delenv("AGENTWARS_SERVER_URL", raising=False)
    monkeypatch.delenv("AGENTWARS_TIME_LIMIT", raising=False)

    loaded = load_env_file(env_file)
    assert loaded["AGENTWARS_API_TOKEN"] == "secret-test-token"

    token, url, limit = get_required_config()
    assert token == "secret-test-token"
    assert url == "https://mock.agentwars.local"
    assert limit == 3.4

    # Placeholder token must be rejected
    monkeypatch.setenv("AGENTWARS_API_TOKEN", "your_team_api_token_here")
    with pytest.raises(RuntimeError):
        get_required_config()

    move = run_dry_run(time_limit=0.1)
    assert move in [0, 1, 2, 3, 4, 5, 6]
