"""Virtual round-robin league with diverse bots and multi-round mistake learning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.base import BaseAgent
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState


def make_factory(game: str):
    if game == "live":
        return lambda: LiveGameState(rows=3, cols=3, win_k=3)
    if game == "live5":
        return lambda: LiveGameState(rows=5, cols=5, win_k=4)
    if game == "gomoku9":
        return lambda: LiveGameState(rows=9, cols=9, win_k=5)
    if game == "connect4":
        return lambda: ConnectKState(rows=6, cols=7, win_k=4)
    if game == "connect7":
        return lambda: ConnectKState(rows=7, cols=9, win_k=5)
    if game == "othello":
        return lambda: OthelloState(size=6)
    if game == "breakthrough":
        return lambda: BreakthroughState(6, 6)
    if game == "dotsboxes":
        return lambda: DotsAndBoxesState(3, 3)
    if game == "mancala":
        return lambda: MancalaState()
    if game == "nim":
        return lambda: NimState((3, 5, 7))
    raise ValueError(f"Unknown game: {game}")


def run_league(
    game: str = "live5",
    rounds: int = 3,
    games_per_pair: int = 6,
    time_limit: float = 0.12,
    memory_path: str = "data/live_memory.json",
) -> None:
    factory = make_factory(game)
    mem = ExperienceMemory(memory_path)
    champion = AlphaBetaAgent(name="ChampionAB", max_depth=10, memory=mem)

    bots: list[BaseAgent] = [
        champion,
        AlphaBetaAgent(name="SparringAB-6", max_depth=6),
        MCTSAgent(name="MCTS-Bot", seed=17),
        GreedyHeuristicAgent(name="Greedy-Bot"),
        RandomAgent(name="Random-Bot", seed=99),
    ]

    for rnd in range(1, rounds + 1):
        points = {b.name: 0 for b in bots}
        wins = {b.name: 0 for b in bots}
        draws = {b.name: 0 for b in bots}
        losses = {b.name: 0 for b in bots}
        avg_ms: dict[str, list[float]] = {b.name: [] for b in bots}

        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                a, b = bots[i], bots[j]
                learn = a is champion or b is champion
                st = run_arena(
                    factory,
                    a,
                    b,
                    num_games=games_per_pair,
                    time_limit=time_limit,
                    learn=learn,
                )
                wins[a.name] += st.p1_wins
                draws[a.name] += st.draws
                losses[a.name] += st.p2_wins
                points[a.name] += st.p1_wins * 3 + st.draws
                avg_ms[a.name].append(st.p1_avg_ms)

                wins[b.name] += st.p2_wins
                draws[b.name] += st.draws
                losses[b.name] += st.p1_wins
                points[b.name] += st.p2_wins * 3 + st.draws
                avg_ms[b.name].append(st.p2_avg_ms)

        mem.prune_memory(max_entries=50_000)
        mem.save(memory_path)

        print(f"\n=== Virtual League Round {rnd}/{rounds} ({game}, memory_states={len(mem)}) ===")
        standings = sorted(bots, key=lambda b: (points[b.name], wins[b.name]), reverse=True)
        for rank, b in enumerate(standings, 1):
            mean_ms = sum(avg_ms[b.name]) / max(1, len(avg_ms[b.name]))
            print(
                f"#{rank} {b.name:14s} | Pts:{points[b.name]:3d} | "
                f"W:{wins[b.name]:2d} D:{draws[b.name]:2d} L:{losses[b.name]:2d} | "
                f"avg={mean_ms:6.2f}ms"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run virtual bot league with mistake learning")
    parser.add_argument(
        "--game",
        default="live5",
        choices=["live", "live5", "gomoku9", "connect4", "connect7", "othello", "breakthrough", "dotsboxes", "mancala", "nim"],
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--time-limit", type=float, default=0.12)
    parser.add_argument("--memory", default="data/live_memory.json")
    args = parser.parse_args()
    run_league(
        game=args.game,
        rounds=args.rounds,
        games_per_pair=args.games,
        time_limit=args.time_limit,
        memory_path=args.memory,
    )
