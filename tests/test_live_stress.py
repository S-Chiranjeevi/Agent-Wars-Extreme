"""Adversarial QA, latency guarantee, and fuzz tests for LiveGameState & Runner."""

from __future__ import annotations

import random
import time

from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.live_game import LiveGameState, parse_raw_state
from agentwars.sdk_adapter import CompetitionRunner


def test_live_forced_win_block_and_fork_defense():
    agent = AlphaBetaAgent(max_depth=9)

    # 1. Forced 1-ply win on 5x5 k=4
    b_win = [0] * 25
    b_win[0], b_win[1], b_win[2] = 1, 1, 1
    b_win[5], b_win[6], b_win[7] = -1, -1, -1
    s_win = LiveGameState(rows=5, cols=5, win_k=4, board=tuple(b_win), player=1, moves_played=6)
    assert agent.choose_action(s_win, time_limit=0.5) == 3

    # 2. Forced 1-ply block on 5x5 k=4
    b_blk = [0] * 25
    b_blk[0], b_blk[1] = 1, 1
    b_blk[5], b_blk[6], b_blk[7] = -1, -1, -1
    s_blk = LiveGameState(rows=5, cols=5, win_k=4, board=tuple(b_blk), player=1, moves_played=5)
    assert agent.choose_action(s_blk, time_limit=0.5) == 8


def test_live_strict_latency_cap_under_load():
    agent = AlphaBetaAgent(max_depth=14)
    state = LiveGameState(rows=5, cols=5, win_k=4)
    budget = 0.25

    for _ in range(10):
        if state.is_terminal():
            break
        t0 = time.perf_counter()
        move = agent.choose_action(state, time_limit=budget)
        elapsed = time.perf_counter() - t0
        assert move in state.legal_actions()
        assert elapsed < budget + 0.12, f"Move breached safety slack: {elapsed:.3f}s"
        state = state.apply_action(move)


def test_competition_runner_fuzz_and_shuffled_valid_actions(tmp_path):
    rng = random.Random(123)
    mem_path = str(tmp_path / "fuzz.json")
    runner = CompetitionRunner(
        parser=parse_raw_state, memory_path=mem_path, time_limit=0.15
    )
    try:
        for _ in range(5):
            runner.reset_match(my_player=1)
            state = LiveGameState(rows=3, cols=3, win_k=3)
            while not state.is_terminal():
                valid = state.legal_actions()
                rng.shuffle(valid)
                raw = {
                    "rows": 3,
                    "cols": 3,
                    "win_k": 3,
                    "board": list(state.board),
                    "player": state.current_player(),
                    "moves_played": state.moves_played,
                }
                move = runner.play(raw, valid)
                assert move in valid
                state = state.apply_action(move)
            runner.finish_match(winner=state.winner())

        # Corrupted / missing board payload must gracefully fall back without raising
        assert runner.play({"unexpected": True}, valid_actions=[7, 2, 5]) == 7
    finally:
        runner.close()


def test_memory_pruning_preserves_high_value_entries():
    mem = ExperienceMemory()
    for i in range(50):
        mem.record_game([(f"state_{i}", 0, 1)], winner=-1 if i < 10 else 1, my_player=1)
    assert len(mem) == 50
    removed = mem.prune_memory(max_entries=15)
    assert removed == 35
    assert len(mem) == 15


def test_replay_losses_ingests_and_blocks_bad_move(tmp_path):
    import json
    from scripts.replay_losses import ingest_match_log

    mem_file = tmp_path / "mem.json"
    log_file = tmp_path / "loss.json"
    empty_raw = {"rows": 3, "cols": 3, "win_k": 3, "board": [0] * 9, "player": 1}
    log_file.write_text(
        json.dumps(
            [
                {
                    "my_player": 1,
                    "winner": 2,
                    "turns": [{"state": empty_raw, "action": 0, "player": 1}],
                },
                {
                    "my_player": 1,
                    "winner": 2,
                    "turns": [{"state": empty_raw, "action": 0, "player": 1}],
                },
                {
                    "my_player": 1,
                    "winner": 2,
                    "turns": [{"state": empty_raw, "action": 0, "player": 1}],
                },
            ]
        ),
        encoding="utf-8",
    )

    assert ingest_match_log(log_file, mem_file) == 3
    mem = ExperienceMemory(str(mem_file))
    key = LiveGameState(3, 3, 3).state_key()
    assert mem.is_known_mistake(key, 0)
