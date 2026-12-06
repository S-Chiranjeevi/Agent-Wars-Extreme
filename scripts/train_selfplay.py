"""Progressive self-play trainer to build opening & blunder-avoidance memory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState


def make_game_factory(game: str):
    if game == "live":
        return lambda: LiveGameState(rows=3, cols=3, win_k=3)
    if game == "live5":
        return lambda: LiveGameState(rows=5, cols=5, win_k=4)
    if game == "connect4":
        return lambda: ConnectKState(rows=6, cols=7, win_k=4)
    raise ValueError(f"Unknown game: {game}")


def train(
    game: str = "live",
    epochs: int = 3,
    games_per_epoch: int = 12,
    time_limit: float = 0.12,
    output_path: str = "data/live_memory.json",
) -> ExperienceMemory:
    factory = make_game_factory(game)
    mem = ExperienceMemory(output_path)
    learner = AlphaBetaAgent(name="LearnerAB", max_depth=8, memory=mem)

    opponents = [
        RandomAgent(seed=42),
        GreedyHeuristicAgent(),
        MCTSAgent(seed=7),
        AlphaBetaAgent(name="SparringAB", max_depth=6),
    ]

    for epoch in range(1, epochs + 1):
        opp = opponents[(epoch - 1) % len(opponents)]
        stats = run_arena(
            factory,
            learner,
            opp,
            num_games=games_per_epoch,
            time_limit=time_limit,
            learn=True,
        )
        mem.prune_memory(max_entries=50_000)
        mem.save(output_path)
        print(
            f"Epoch {epoch}/{epochs} vs {opp.name}: "
            f"W={stats.p1_wins} D={stats.draws} L={stats.p2_wins} | "
            f"WR={stats.p1_win_rate:.1%} | avg={stats.p1_avg_ms:.2f}ms max={stats.p1_max_ms:.2f}ms | "
            f"states={len(mem)}"
        )
    return mem


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AgentWars self-play memory")
    parser.add_argument("--game", default="live", choices=["live", "live5", "connect4"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--time-limit", type=float, default=0.12)
    parser.add_argument("--out", default="data/live_memory.json")
    args = parser.parse_args()
    train(
        game=args.game,
        epochs=args.epochs,
        games_per_epoch=args.games,
        time_limit=args.time_limit,
        output_path=args.out,
    )
