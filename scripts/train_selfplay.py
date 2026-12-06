"""Progressive self-play trainer for AgentWars opening & blunder-avoidance book.

Runs progressive epochs:
  1. AlphaBeta vs GreedyHeuristicAgent
  2. AlphaBeta vs MCTSAgent
  3. AlphaBeta vs AlphaBeta (self-play)
on `LiveGameState` and saves the pruned book to `agentwars/data/trained_book.json`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Callable, Hashable, Optional

# Ensure repo root is importable when invoked as `python scripts/train_selfplay.py`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agentwars.arena import run_arena
from agentwars.core.base import GameState
from agentwars.core.baselines import GreedyHeuristicAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState


def canonicalize_grid_move(
    board: tuple[int, ...],
    player: int,
    consecutive_passes: int,
    action: int,
    rows: int,
    cols: int,
) -> tuple[Hashable, int]:
    """Map a grid `(board, player, consecutive_passes)` + `action` to its D4/D2 canonical form."""
    n = rows * cols
    if len(board) != n or not (0 <= action < n):
        return (board, player, consecutive_passes), action

    ar, ac = divmod(action, cols)
    transforms: list[Callable[[int, int], tuple[int, int]]] = [
        lambda r, c: (r, c),
        lambda r, c: (r, cols - 1 - c),
        lambda r, c: (rows - 1 - r, c),
        lambda r, c: (rows - 1 - r, cols - 1 - c),
    ]
    if rows == cols:
        transforms.extend(
            [
                lambda r, c: (c, r),
                lambda r, c: (c, rows - 1 - r),
                lambda r, c: (cols - 1 - c, r),
                lambda r, c: (cols - 1 - c, rows - 1 - r),
            ]
        )

    best_board: Optional[tuple[int, ...]] = None
    best_action = action
    for fn in transforms:
        cand = [0] * n
        for r in range(rows):
            for c in range(cols):
                nr, nc = fn(r, c)
                cand[nr * cols + nc] = board[r * cols + c]
        cand_t = tuple(cand)
        nar, nac = fn(ar, ac)
        n_act = nar * cols + nac
        if best_board is None or cand_t < best_board or (cand_t == best_board and n_act < best_action):
            best_board = cand_t
            best_action = n_act

    assert best_board is not None
    return (best_board, player, consecutive_passes), best_action
from agentwars.games.othello import OthelloState

DEFAULT_BOOK_PATH = os.path.join(
    _REPO_ROOT, "agentwars", "data", "trained_book.json"
)


def _game_spec(game: str) -> tuple[Callable[[], GameState], tuple[int, int], str]:
    if game == "live":
        return lambda: LiveGameState(rows=3, cols=3, win_k=3), (3, 3), "cell"
    if game == "live5":
        return lambda: LiveGameState(rows=5, cols=5, win_k=4), (5, 5), "cell"
    if game == "connect4":
        return lambda: ConnectKState(rows=6, cols=7, win_k=4), (6, 7), "col"
    if game == "othello":
        return lambda: OthelloState(size=6), (6, 6), "cell"
    raise ValueError(f"Unknown game: {game!r}")


def train_selfplay(
    game: str = "live5",
    output_path: str = DEFAULT_BOOK_PATH,
    greedy_games: int = 12,
    mcts_games: int = 8,
    selfplay_games: int = 10,
    max_depth: int = 5,
    time_limit: float = 0.12,
    max_entries: int = 2000,
    eval_games: int = 10,
) -> ExperienceMemory:
    initial_fn, board_shape, action_mode = _game_spec(game)
    memory = ExperienceMemory(
        filepath=None,
        board_shape=board_shape,
        action_mode=action_mode,
    )

    ab_learner = AlphaBetaAgent(
        name="AlphaBetaLearner", max_depth=max_depth, memory=memory
    )

    print(f"=== Progressive Self-Play Training ({game}) ===")

    # Epoch 1: AlphaBeta vs GreedyHeuristicAgent
    greedy = GreedyHeuristicAgent(name="GreedyHeuristic")
    s1 = run_arena(
        initial_fn, ab_learner, greedy, num_games=greedy_games, time_limit=time_limit, learn=True
    )
    print(
        f"[Epoch 1: AB vs Greedy] AB wins={s1.p1_wins}, Greedy wins={s1.p2_wins}, "
        f"draws={s1.draws}, win_rate={s1.p1_win_rate:.2%}, states={len(memory)}"
    )

    # Epoch 2: AlphaBeta vs MCTSAgent
    mcts = MCTSAgent(name="MCTS", seed=42)
    s2 = run_arena(
        initial_fn, ab_learner, mcts, num_games=mcts_games, time_limit=time_limit, learn=True
    )
    print(
        f"[Epoch 2: AB vs MCTS]   AB wins={s2.p1_wins}, MCTS wins={s2.p2_wins}, "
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
        f"[Epoch 3: AB vs AB]     P1 wins={s3.p1_wins}, P2 wins={s3.p2_wins}, "
        f"draws={s3.draws}, states={len(memory)}"
    )

    removed = memory.prune_memory(max_entries=max_entries)
    t_save0 = time.perf_counter()
    memory.save(output_path)
    save_ms = (time.perf_counter() - t_save0) * 1000.0

    t_load0 = time.perf_counter()
    reloaded = ExperienceMemory(
        filepath=output_path,
        board_shape=board_shape,
        action_mode=action_mode,
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(
        f"[Saved] {output_path} (entries={len(reloaded)}, pruned={removed}, "
        f"save={save_ms:.2f}ms, load={load_ms:.2f}ms)"
    )

    # Verification: memorized agent vs un-memorized baseline
    if eval_games > 0:
        mem_agent = AlphaBetaAgent(
            name="AlphaBetaMemorized", max_depth=max_depth, memory=reloaded
        )
        baseline_agent = AlphaBetaAgent(
            name="AlphaBetaBaseline", max_depth=max_depth, memory=ExperienceMemory()
        )
        eval_stats = run_arena(
            initial_fn,
            mem_agent,
            baseline_agent,
            num_games=eval_games,
            time_limit=time_limit,
            learn=False,
        )
        print(
            f"[Verify: Memorized vs Un-memorized] "
            f"Memorized={eval_stats.p1_wins}, Baseline={eval_stats.p2_wins}, "
            f"Draws={eval_stats.draws}, WinRate={eval_stats.p1_win_rate:.2%}"
        )

    return reloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgentWars self-play opening book.")
    parser.add_argument(
        "--game", choices=("live", "live5", "connect4", "othello"), default="live5"
    )
    parser.add_argument("--output", default=DEFAULT_BOOK_PATH)
    parser.add_argument("--greedy-games", type=int, default=12)
    parser.add_argument("--mcts-games", type=int, default=8)
    parser.add_argument("--selfplay-games", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--time-limit", type=float, default=0.12)
    parser.add_argument("--max-entries", type=int, default=2000)
    parser.add_argument("--eval-games", type=int, default=10)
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


def train(
    game: str = "live5",
    output_path: str = DEFAULT_BOOK_PATH,
    epochs: Optional[int] = None,
    games_per_epoch: Optional[int] = None,
    greedy_games: int = 12,
    mcts_games: int = 8,
    selfplay_games: int = 10,
    max_depth: int = 5,
    time_limit: float = 0.12,
    max_entries: int = 2000,
    eval_games: int = 10,
) -> ExperienceMemory:
    if epochs is not None and games_per_epoch is not None:
        greedy_games = max(1, games_per_epoch)
        mcts_games = max(1, games_per_epoch)
        selfplay_games = max(1, games_per_epoch * epochs)
    if game == "all":
        mem = ExperienceMemory(filepath=None, board_shape=(3, 3), action_mode="cell")
        for g in ("live", "live5"):
            sub = train_selfplay(
                game=g,
                output_path=output_path,
                greedy_games=greedy_games,
                mcts_games=mcts_games,
                selfplay_games=selfplay_games,
                max_depth=max_depth,
                time_limit=time_limit,
                max_entries=max_entries,
                eval_games=eval_games,
            )
            mem = sub
        return mem
    return train_selfplay(
        game=game,
        output_path=output_path,
        greedy_games=greedy_games,
        mcts_games=mcts_games,
        selfplay_games=selfplay_games,
        max_depth=max_depth,
        time_limit=time_limit,
        max_entries=max_entries,
        eval_games=eval_games,
    )
