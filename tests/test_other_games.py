"""Tests for Breakthrough (chess-lite), Nim, and Connect-7 adapters."""

from __future__ import annotations

from agentwars.arena import run_arena
from agentwars.core.baselines import RandomAgent
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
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


def test_dots_and_boxes_extra_turn_and_domination():
    # Completing a box grants an extra turn
    edges = [0] * 24
    edges[0] = edges[3] = edges[12] = 1  # 3 sides of top-left box
    s = DotsAndBoxesState(3, 3, edges=tuple(edges), player=1)
    nxt = s.apply_action(13)  # 4th side completes box
    assert nxt.scores == (1, 0)
    assert nxt.current_player() == 1

    champ = HybridPortfolioAgent(max_depth=10)
    rnd = RandomAgent(seed=55)
    stats = run_arena(lambda: DotsAndBoxesState(3, 3), champ, rnd, num_games=4, time_limit=0.12)
    assert stats.p1_wins == 4


def test_mancala_extra_turn_and_domination():
    s = MancalaState(player=1)
    # Pit 2 has 4 stones -> lands in store index 6 -> extra turn!
    nxt = s.apply_action(2)
    assert nxt.current_player() == 1
    assert nxt.pits[6] == 1

    champ = HybridPortfolioAgent(max_depth=10)
    rnd = RandomAgent(seed=77)
    stats = run_arena(lambda: MancalaState(), champ, rnd, num_games=4, time_limit=0.12)
    assert stats.p1_wins == 4


def test_gomoku9_hybrid_switches_cleanly():
    champ = HybridPortfolioAgent(max_depth=6, mcts_branch_threshold=36)
    rnd = RandomAgent(seed=88)
    stats = run_arena(lambda: LiveGameState(9, 9, 5), champ, rnd, num_games=2, time_limit=0.45)
    assert stats.p1_wins == 2


def test_connect4_diagonal_threat_block_regression():
    # Diagonal threat across cols 3..6: opponent (-1) at (5,3), (4,4), (3,5) and support under (2,6)
    s = ConnectKState(6, 7, 4)
    # Build playable diagonal threat at col 6 row 2 by filling cols 3..6 cleanly
    moves = [
        (3, -1), (4, 1), (4, -1),
        (5, 1), (5, 1), (5, -1),
        (6, 1), (6, 1), (6, 1),
    ]
    b = [0] * 42
    heights = [0] * 7
    for col, p in moves:
        r = 5 - heights[col]
        b[r * 7 + col] = p
        heights[col] += 1
    state = ConnectKState(
        6, 7, 4, board=tuple(b), heights=tuple(heights), player=1, moves_played=len(moves)
    )
    ab = AlphaBetaAgent(max_depth=6)
    # Opponent threatens immediate diagonal win at col 6 -> Agent MUST block at col 6
    assert ab.choose_action(state, time_limit=0.3) == 6
