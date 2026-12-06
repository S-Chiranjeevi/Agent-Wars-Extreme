"""Championship benchmark suite comparing candidate agents on win rate & speed."""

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
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState
from agentwars.games.othello import OthelloState


def run_benchmark(time_limit: float = 0.2, games: int = 8) -> None:
    suites = [
        ("LiveGrid-3x3", lambda: LiveGameState(3, 3, 3)),
        ("LiveGrid-5x5-k4", lambda: LiveGameState(5, 5, 4)),
        ("Connect4-6x7", lambda: ConnectKState(6, 7, 4)),
        ("Othello-6x6", lambda: OthelloState(6)),
    ]

    for title, factory in suites:
        print(f"\n=== {title} (games={games}, budget={time_limit:.2f}s/move) ===")
        ab = AlphaBetaAgent(name="AlphaBeta-12", max_depth=12)
        mcts = MCTSAgent(name="MCTS", seed=11)
        greedy = GreedyHeuristicAgent(name="Greedy")
        rnd = RandomAgent(name="Random", seed=23)

        for challenger, baseline in [(ab, greedy), (ab, mcts), (mcts, rnd)]:
            st = run_arena(
                factory, challenger, baseline, num_games=games, time_limit=time_limit, learn=False
            )
            print(
                f"{challenger.name:12s} vs {baseline.name:10s} | "
                f"W:{st.p1_wins:2d} D:{st.draws:2d} L:{st.p2_wins:2d} "
                f"({st.p1_win_rate:5.1%}) | "
                f"avg={st.p1_avg_ms:6.2f}ms max={st.p1_max_ms:6.2f}ms"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgentWars benchmark suite")
    parser.add_argument("--time-limit", type=float, default=0.20)
    parser.add_argument("--games", type=int, default=8)
    args = parser.parse_args()
    run_benchmark(time_limit=args.time_limit, games=args.games)
