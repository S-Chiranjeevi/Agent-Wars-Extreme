"""Progressive self-play trainer for AgentWars opening & blunder-avoidance book.

Runs progressive epochs:
  1. AlphaBeta vs GreedyHeuristicAgent
  2. AlphaBeta vs MCTSAgent
  3. AlphaBeta vs AlphaBeta (self-play)
across 3x3, 4x4, 5x5, and 6x6 `LiveGameState` boards with D4 symmetry
canonicalization, and saves the pruned book to `agentwars/data/trained_book.json`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Callable, Hashable

# Ensure repo root is importable when invoked as `python scripts/train_selfplay.py`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agentwars.arena import run_arena
from agentwars.core.base import GameState
from agentwars.core.baselines import GreedyHeuristicAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory, make_grid_symmetry_fn
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState
from agentwars.games.othello import OthelloState

DEFAULT_BOOK_PATH = os.path.join(
    _REPO_ROOT, "agentwars", "data", "trained_book.json"
)

_LIVE_SIZES: tuple[tuple[str, int, int, int], ...] = (
    ("live3", 3, 3, 3),
    ("live4", 4, 4, 4),
    ("live5", 5, 5, 4),
    ("live6", 6, 6, 4),
)


def make_multi_live_symmetry_fn() -> Callable[[Hashable, Any], tuple[Hashable, Any]]:
    """Canonicalize 3x3..6x6 LiveGameState (D4) and 6x7 ConnectKState (mirror) keys."""
    by_len = {
        rows * cols: make_grid_symmetry_fn(rows, cols, action_mode="cell")
        for _, rows, cols, _ in _LIVE_SIZES
    }
    by_len[42] = make_grid_symmetry_fn(6, 7, action_mode="col")

    def canonicalize(state_key: Hashable, action: Any) -> tuple[Hashable, Any]:
        if (
            isinstance(state_key, tuple)
            and state_key
            and isinstance(state_key[0], tuple)
        ):
            fn = by_len.get(len(state_key[0]))
            if fn is not None:
                return fn(state_key, action)
        return state_key, action

    return canonicalize


def _game_specs(
    game: str,
) -> tuple[list[tuple[str, Callable[[], GameState]]], Callable[[Hashable, Any], tuple[Hashable, Any]]]:
    if game == "all":
        specs: list[tuple[str, Callable[[], GameState]]] = [
            (
                label,
                (lambda r=r, c=c, k=k: LiveGameState(rows=r, cols=c, win_k=k)),
            )
            for label, r, c, k in _LIVE_SIZES
        ]
        specs.append(("connect4", lambda: ConnectKState(rows=6, cols=7, win_k=4)))
        return specs, make_multi_live_symmetry_fn()
    if game == "live":
        return [("live3", lambda: LiveGameState(rows=3, cols=3, win_k=3))], make_grid_symmetry_fn(3, 3, "cell")
    if game == "live4":
        return [("live4", lambda: LiveGameState(rows=4, cols=4, win_k=4))], make_grid_symmetry_fn(4, 4, "cell")
    if game == "live5":
        return [("live5", lambda: LiveGameState(rows=5, cols=5, win_k=4))], make_grid_symmetry_fn(5, 5, "cell")
    if game == "live6":
        return [("live6", lambda: LiveGameState(rows=6, cols=6, win_k=4))], make_grid_symmetry_fn(6, 6, "cell")
    if game == "connect4":
        return [("connect4", lambda: ConnectKState(rows=6, cols=7, win_k=4))], make_grid_symmetry_fn(6, 7, "col")
    if game == "othello":
        return [("othello", lambda: OthelloState(size=6))], make_grid_symmetry_fn(6, 6, "cell")
    raise ValueError(f"Unknown game: {game!r}")


def train_selfplay(
    game: str = "all",
    output_path: str = DEFAULT_BOOK_PATH,
    greedy_games: int = 8,
    mcts_games: int = 6,
    selfplay_games: int = 6,
    max_depth: int = 6,
    time_limit: float = 0.08,
    max_entries: int = 2000,
    eval_games: int = 6,
) -> ExperienceMemory:
    specs, sym_fn = _game_specs(game)
    memory = ExperienceMemory(filepath=None, symmetry_fn=sym_fn)

    ab_learner = AlphaBetaAgent(
        name="AlphaBetaLearner", max_depth=max_depth, memory=memory
    )

    for label, initial_fn in specs:
        print(f"=== Progressive Self-Play Training ({label}) ===")

        # Epoch 1: AlphaBeta vs GreedyHeuristicAgent
        greedy = GreedyHeuristicAgent(name="GreedyHeuristic")
        s1 = run_arena(
            initial_fn, ab_learner, greedy, num_games=greedy_games, time_limit=time_limit, learn=True
        )
        print(
            f"[{label} | AB vs Greedy] AB wins={s1.p1_wins}, Greedy wins={s1.p2_wins}, "
            f"draws={s1.draws}, win_rate={s1.p1_win_rate:.2%}, states={len(memory)}"
        )

        # Epoch 2: AlphaBeta vs MCTSAgent
        mcts = MCTSAgent(name="MCTS", seed=42)
        s2 = run_arena(
            initial_fn, ab_learner, mcts, num_games=mcts_games, time_limit=time_limit, learn=True
        )
        print(
            f"[{label} | AB vs MCTS]   AB wins={s2.p1_wins}, MCTS wins={s2.p2_wins}, "
            f"draws={s2.draws}, win_rate={s2.p1_win_rate:.2%}, states={len(memory)}"
        )

        # Epoch 3: AlphaBeta vs AlphaBeta (self-play)
        ab_sparring = AlphaBetaAgent(
            name="AlphaBetaSparring", max_depth=max_depth, memory=memory
        )
        s3 = run_arena(
            initial_fn, ab_learner, ab_sparring, num_games=selfplay_games, time_limit=time_limit, learn=True
        )
        print(
            f"[{label} | AB vs AB]     P1 wins={s3.p1_wins}, P2 wins={s3.p2_wins}, "
            f"draws={s3.draws}, states={len(memory)}"
        )

    removed = memory.prune_memory(max_entries=max_entries)
    t_save0 = time.perf_counter()
    memory.save(output_path)
    save_ms = (time.perf_counter() - t_save0) * 1000.0

    t_load0 = time.perf_counter()
    reloaded = ExperienceMemory(filepath=output_path, symmetry_fn=sym_fn)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(
        f"[Saved] {output_path} (entries={len(reloaded)}, pruned={removed}, "
        f"save={save_ms:.2f}ms, load={load_ms:.2f}ms)"
    )

    # Verification on the last/largest bracket against un-memorized baseline
    if eval_games > 0:
        verify_label, verify_fn = specs[-1]
        mem_agent = AlphaBetaAgent(
            name="AlphaBetaMemorized", max_depth=max_depth, memory=reloaded
        )
        baseline_agent = AlphaBetaAgent(
            name="AlphaBetaBaseline", max_depth=max_depth, memory=ExperienceMemory()
        )
        eval_stats = run_arena(
            verify_fn,
            mem_agent,
            baseline_agent,
            num_games=eval_games,
            time_limit=time_limit,
            learn=False,
        )
        print(
            f"[Verify ({verify_label}): Memorized vs Un-memorized] "
            f"Memorized={eval_stats.p1_wins}, Baseline={eval_stats.p2_wins}, "
            f"Draws={eval_stats.draws}, WinRate={eval_stats.p1_win_rate:.2%}"
        )

    return reloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgentWars self-play opening book.")
    parser.add_argument(
        "--game",
        choices=("all", "live", "live4", "live5", "live6", "connect4", "othello"),
        default="all",
    )
    parser.add_argument("--output", default=DEFAULT_BOOK_PATH)
    parser.add_argument("--greedy-games", type=int, default=8)
    parser.add_argument("--mcts-games", type=int, default=6)
    parser.add_argument("--selfplay-games", type=int, default=6)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--time-limit", type=float, default=0.08)
    parser.add_argument("--max-entries", type=int, default=2000)
    parser.add_argument("--eval-games", type=int, default=6)
    args = parser.parse_args()

    train_selfplay(
        game=args.game,
        output_path=args.output,
        greedy_games=args.greedy_games,
        mcts_games=args.mcts_games,
        selfplay_games=args.selfplay_games,
        max_depth=args.max_depth,
        time_limit=args.time_limit,
        max_entries=args.max_entries,
        eval_games=args.eval_games,
    )


if __name__ == "__main__":
    main()
