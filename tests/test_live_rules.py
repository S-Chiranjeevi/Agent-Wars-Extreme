"""Parity and edge-case tests for LiveGameState and parse_raw_state."""

from __future__ import annotations

import pytest

from agentwars.games.live_game import LiveGameState, normalize_player, parse_raw_state


def test_player_normalization():
    assert normalize_player(1) == 1
    assert normalize_player("P1") == 1
    assert normalize_player(2) == -1
    assert normalize_player(-1) == -1
    assert normalize_player("P2") == -1
    with pytest.raises(ValueError):
        normalize_player(99)


def test_legal_actions_and_apply_action():
    state = LiveGameState(rows=3, cols=3, win_k=3)
    assert state.current_player() == 1
    assert state.legal_actions() == list(range(9))

    nxt = state.apply_action(4)
    assert nxt.current_player() == -1
    assert 4 not in nxt.legal_actions()
    assert nxt.moves_played == 1
    assert state.state_key() != nxt.state_key()

    with pytest.raises(ValueError):
        nxt.apply_action(4)
    with pytest.raises(ValueError):
        nxt.apply_action(99)


def test_win_and_draw_detection():
    # Player 1 wins top row
    s = LiveGameState()
    for move in (0, 3, 1, 4, 2):
        s = s.apply_action(move)
    assert s.is_terminal()
    assert s.winner() == 1
    assert s.legal_actions() == []

    # Draw board
    draw_board = (
        1, -1, 1,
        1, -1, -1,
        -1, 1, 1,
    )
    draw_state = LiveGameState(board=draw_board, player=1, moves_played=9)
    assert draw_state.is_terminal()
    assert draw_state.winner() == 0
    assert draw_state.evaluate(1) == 0.0


def test_parse_raw_state_2d_and_1d():
    raw_2d = {
        "board": [
            [1, 0, 2],
            [0, 1, 0],
            [0, 0, 0],
        ],
        "player": 2,
        "win_k": 3,
    }
    s = parse_raw_state(raw_2d)
    assert s.rows == 3 and s.cols == 3
    assert s.current_player() == -1
    assert s.board == (1, 0, -1, 0, 1, 0, 0, 0, 0)
    assert not s.is_terminal()
