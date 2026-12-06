"""Championship benchmark suite comparing candidate agents across all 7 games."""

from __future__ import annotations

import argparse
import sys
from statistics import mean
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.metrics import SearchMetrics
from agentwars.core.mcts import MCTSAgent
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState


class MeasuredPortfolioAgent(HybridPortfolioAgent):
    """Collect per-decision engine metrics for benchmark output."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_samples: list[SearchMetrics] = []

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        action = super().choose_action(state, valid_actions, time_limit)
        self.search_samples.append(self.last_search)
        return action


def run_benchmark(time_limit: float = 0.15, games: int = 6) -> None:
    suites = [
        ("LiveGrid-3x3", lambda: LiveGameState(3, 3, 3)),
        ("LiveGrid-5x5-k4", lambda: LiveGameState(5, 5, 4)),
        ("Gomoku-9x9-k5", lambda: LiveGameState(9, 9, 5)),
        ("Connect4-6x7", lambda: ConnectKState(6, 7, 4)),
        ("Connect7-7x9-k5", lambda: ConnectKState(7, 9, 5)),
        ("Othello-6x6", lambda: OthelloState(6)),
        ("Breakthrough-6x6", lambda: BreakthroughState(6, 6)),
        ("DotsAndBoxes-3x3", lambda: DotsAndBoxesState(3, 3)),
        ("Mancala-6pits", lambda: MancalaState()),
        ("Nim-3-5-7", lambda: NimState((3, 5, 7))),
    ]

    for title, factory in suites:
        print(f"\n=== {title} (games={games}, budget={time_limit:.2f}s/move) ===")
        champ = MeasuredPortfolioAgent(name="HybridAB-LMR", max_depth=12)
        mcts = MCTSAgent(name="MCTS", seed=11)
        greedy = GreedyHeuristicAgent(name="Greedy")
        rnd = RandomAgent(name="Random", seed=23)

        for baseline in (rnd, greedy, mcts):
            champ.search_samples.clear()
            st = run_arena(
                factory, champ, baseline, num_games=games, time_limit=time_limit, learn=False
            )
            print(
                f"{champ.name:14s} vs {baseline.name:10s} | "
                f"W:{st.p1_wins:2d} D:{st.draws:2d} L:{st.p2_wins:2d} "
                f"({st.p1_win_rate:5.1%}) | "
                f"avg={st.p1_avg_ms:6.2f}ms max={st.p1_max_ms:6.2f}ms"
            )
            alpha = [m for m in champ.search_samples if m.engine == "alpha-beta"]
            mcts_samples = [m for m in champ.search_samples if m.engine == "mcts"]
            if alpha:
                depth = mean(m.completed_depth for m in alpha)
                nps = mean(m.nodes_per_second for m in alpha)
                print(f"  Alpha-Beta decisions={len(alpha)} depth={depth:.2f} nodes/s={nps:.0f}")
            if mcts_samples:
                ips = mean(m.iterations_per_second for m in mcts_samples)
                print(f"  MCTS decisions={len(mcts_samples)} simulations/s={ips:.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgentWars 7-game benchmark suite")
    parser.add_argument("--time-limit", type=float, default=0.15)
    parser.add_argument("--games", type=int, default=6)
    args = parser.parse_args()
    run_benchmark(time_limit=args.time_limit, games=args.games)
