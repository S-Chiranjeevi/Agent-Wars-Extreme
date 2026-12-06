"""Tests for AlphaBetaAgent tactics, time budget, and mistake-avoidance learning."""

from __future__ import annotations

import os
import time

from agentwars.arena import run_arena
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.grid_k import GridKState


def test_immediate_win_and_block_tictactoe():
    agent = AlphaBetaAgent(max_depth=9)

    # Player 1 can win immediately at index 2 (row 0, col 2)
    win_board = (
        1, 1, 0,
        -1, -1, 0,
        0, 0, 0,
    )
    s_win = GridKState(3, 3, 3, board=win_board, player=1, moves_played=4)
    assert agent.choose_action(s_win, time_limit=1.0) == 2

    # Player 1 must block -1 from winning at index 5
    block_board = (
        1, 0, 0,
        -1, -1, 0,
        1, 0, 0,
    )
    s_block = GridKState(3, 3, 3, board=block_board, player=1, moves_played=4)
    assert agent.choose_action(s_block, time_limit=1.0) == 5


def test_alphabeta_never_exceeds_time_limit():
    agent = AlphaBetaAgent(max_depth=20)
    # Connect-7 on 7x9 board (large search space)
    state = ConnectKState(rows=7, cols=9, win_k=5)
    t0 = time.perf_counter()
    action = agent.choose_action(state, time_limit=0.20)
    elapsed = time.perf_counter() - t0
    assert action in state.legal_actions()
    assert elapsed < 0.30, f"Search exceeded budget: {elapsed:.3f}s"


def test_transposition_table_is_retained_across_turns():
    agent = AlphaBetaAgent(max_depth=1, tt_capacity=2)
    first_state = GridKState(3, 3, 3)
    first_key = first_state.state_key()
    agent.choose_action(first_state, time_limit=0.2)

    second_state = first_state.apply_action(4)
    second_key = second_state.state_key()
    agent.choose_action(second_state, time_limit=0.2)

    # Refresh the first root before inserting a third position so the less
    # recently searched subtree, rather than the useful root, is evicted.
    agent.choose_action(first_state, time_limit=0.2)
    third_state = second_state.apply_action(0)
    third_key = third_state.state_key()
    agent.choose_action(third_state, time_limit=0.2)

    assert first_key in agent._tt
    assert second_key not in agent._tt
    assert third_key in agent._tt
    assert len(agent._tt) <= agent.tt_capacity


def test_experience_memory_learns_and_avoids_mistakes(tmp_path):
    mem_file = str(tmp_path / "mem.json")
    mem = ExperienceMemory(mem_file)
    state = GridKState(3, 3, 3)
    sk = state.state_key()

    # Simulate 3 losses where move 0 was played by player 1
    mem.record_game([(sk, 0, 1), (sk, 4, -1)], winner=-1, my_player=1)
    mem.record_game([(sk, 0, 1), (sk, 4, -1)], winner=-1, my_player=1)
    mem.record_game([(sk, 0, 1), (sk, 4, -1)], winner=-1, my_player=1)

    assert mem.is_known_mistake(sk, 0)
    assert mem.get_bias(sk, 0) < 0

    # Reload from disk and verify persistence
    mem2 = ExperienceMemory(mem_file)
    assert mem2.is_known_mistake(sk, 0)

    # Agent with this memory should avoid move 0 at depth 1
    agent = AlphaBetaAgent(max_depth=1, memory=mem2)
    chosen = agent.choose_action(state, time_limit=0.5)
    assert chosen != 0


def test_alphabeta_dominates_connect4_and_tictactoe():
    ab_ttt = AlphaBetaAgent(max_depth=9)
    rnd = RandomAgent(seed=42)
    stats_ttt = run_arena(
        lambda: GridKState(3, 3, 3), ab_ttt, rnd, num_games=10, time_limit=0.15
    )
    assert stats_ttt.p2_wins == 0, f"AlphaBeta lost in TicTacToe: {stats_ttt}"

    ab_c4 = AlphaBetaAgent(max_depth=6)
    greedy = GreedyHeuristicAgent()
    stats_c4 = run_arena(
        lambda: ConnectKState(6, 7, 4), ab_c4, greedy, num_games=6, time_limit=0.25
    )
    assert stats_c4.p1_wins >= stats_c4.p2_wins
    assert stats_c4.p1_max_ms < 350.0
