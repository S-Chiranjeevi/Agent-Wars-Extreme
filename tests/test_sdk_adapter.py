"""Tests for CompetitionRunner SDK adapter."""

from __future__ import annotations

from agentwars.games.connect_k import ConnectKState
from agentwars.sdk_adapter import CompetitionRunner


def test_competition_runner_never_crashes_and_learns(tmp_path):
    mem_path = str(tmp_path / "live.json")

    def parse(raw):
        return ConnectKState(
            rows=6,
            cols=7,
            win_k=4,
            board=tuple(raw["board"]),
            heights=tuple(raw["heights"]),
            player=raw["player"],
        )

    runner = CompetitionRunner(parser=parse, memory_path=mem_path, time_limit=0.2)
    runner.reset_match(my_player=1)

    raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
    move = runner.play(raw_state, valid_actions=[0, 1, 2, 3, 4, 5, 6])
    assert move in [0, 1, 2, 3, 4, 5, 6]
    runner.finish_match(winner=1)

    # Bad parser should safely fall back to valid_actions[0] instead of crashing
    bad_runner = CompetitionRunner(
        parser=lambda _: 1 / 0, memory_path=mem_path, time_limit=0.2
    )
    assert bad_runner.play(raw_state, valid_actions=[3, 4]) == 3
