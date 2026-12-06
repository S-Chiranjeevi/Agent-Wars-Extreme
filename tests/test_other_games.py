"""Tests for Breakthrough (chess-lite), Nim, and Connect-7 adapters."""

from __future__ import annotations

from agentwars.arena import run_arena
from agentwars.core.baselines import RandomAgent
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.nim import NimState


def test_breakthrough_alphabeta_crushes_random():
    ab = AlphaBetaAgent(max_depth=6)
    rnd = RandomAgent(seed=10)
    stats = run_arena(lambda: BreakthroughState(6, 6), ab, rnd, num_games=4, time_limit=0.12)
    assert stats.p1_wins == 4, f"Expected 4/4 wins in Breakthrough: {stats}"
    assert stats.p1_max_ms < 250.0


def test_nim_optimal_play_from_winning_position():
    ab = AlphaBetaAgent(max_depth=10)
    # Initial (3, 5, 7) has XOR = 3^5^7 = 1 != 0 -> P1 forced win by taking 1 from heap 0 -> (2, 5, 7)
    s = NimState((3, 5, 7), player=1)
    move = ab.choose_action(s, time_limit=0.2)
    nxt = s.apply_action(move)
    x = 0
    for h in nxt.heaps:
        x ^= h
    assert x == 0, f"Expected nim-sum 0 move, got {move} -> {nxt.heaps}"


def test_connect7_beats_random_quickly():
    ab = AlphaBetaAgent(max_depth=6)
    rnd = RandomAgent(seed=33)
    stats = run_arena(lambda: ConnectKState(7, 9, 5), ab, rnd, num_games=4, time_limit=0.12)
    assert stats.p1_wins == 4
    assert stats.p1_max_ms < 250.0
