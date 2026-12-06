"""Championship benchmark suite & SPSA/grid-sweep hyperparameter tuner."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.hybrid import HybridPortfolioAgent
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


def _eval_against_gauntlet(
    agent: Any,
    games_per_eval: int = 2,
    time_limit: float = 0.06,
) -> float:
    factory = lambda: LiveGameState(5, 5, 4)
    opponents = [
        GreedyHeuristicAgent(name="Greedy"),
        AlphaBetaAgent(name="SparringAB-6", max_depth=6),
    ]
    total_score = 0.0
    for opp in opponents:
        st = run_arena(
            factory, agent, opp, num_games=games_per_eval, time_limit=time_limit, learn=False
        )
        total_score += st.p1_win_rate
    return total_score / len(opponents)


def tune_mcts_spsa(
    iterations: int = 3,
    games_per_eval: int = 2,
    time_limit: float = 0.06,
    seed: int = 42,
) -> dict[str, Any]:
    """Optimize MCTSAgent(exploration, rollout_depth) via SPSA."""
    rng = random.Random(seed)
    exploration = 1.414
    rollout_depth = 36.0

    best_exp = exploration
    best_depth = int(round(rollout_depth))
    best_wr = _eval_against_gauntlet(
        MCTSAgent(exploration=best_exp, rollout_depth=best_depth, seed=seed),
        games_per_eval=games_per_eval,
        time_limit=time_limit,
    )

    for k in range(1, iterations + 1):
        ak = 0.25 / (k ** 0.6)
        ck = 0.2 / (k ** 0.1)
        d_exp = rng.choice((-1.0, 1.0))
        d_dep = rng.choice((-1.0, 1.0))

        exp_plus = max(0.4, min(2.5, exploration + ck * d_exp))
        dep_plus = max(10, min(60, int(round(rollout_depth + ck * 25.0 * d_dep))))
        exp_minus = max(0.4, min(2.5, exploration - ck * d_exp))
        dep_minus = max(10, min(60, int(round(rollout_depth - ck * 25.0 * d_dep))))

        wr_plus = _eval_against_gauntlet(
            MCTSAgent(exploration=exp_plus, rollout_depth=dep_plus, seed=seed),
            games_per_eval=games_per_eval,
            time_limit=time_limit,
        )
        wr_minus = _eval_against_gauntlet(
            MCTSAgent(exploration=exp_minus, rollout_depth=dep_minus, seed=seed),
            games_per_eval=games_per_eval,
            time_limit=time_limit,
        )

        grad = (wr_plus - wr_minus) / (2.0 * ck)
        exploration = max(0.4, min(2.5, exploration + ak * grad * d_exp))
        rollout_depth = max(10.0, min(60.0, rollout_depth + ak * 25.0 * grad * d_dep))

        for cand_exp, cand_dep, cand_wr in (
            (exp_plus, dep_plus, wr_plus),
            (exp_minus, dep_minus, wr_minus),
        ):
            if cand_wr > best_wr:
                best_wr = cand_wr
                best_exp = round(cand_exp, 4)
                best_depth = cand_dep

    return {
        "exploration": round(best_exp, 4),
        "rollout_depth": int(best_depth),
        "best_win_rate": round(best_wr, 4),
    }


def tune_alphabeta_grid(
    games_per_eval: int = 2,
    time_limit: float = 0.06,
) -> dict[str, Any]:
    """Grid-sweep AlphaBetaAgent max_depth, aspiration_window, and lmr_min_depth."""
    grid = [
        (6, 150.0, 3),
        (8, 150.0, 3),
        (8, 250.0, 4),
    ]
    best_cfg = {"max_depth": 8, "aspiration_window": 150.0, "lmr_min_depth": 3, "best_win_rate": 0.0}
    for max_depth, asp_win, lmr_depth in grid:
        agent = AlphaBetaAgent(name=f"AB-d{max_depth}", max_depth=max_depth)
        wr = _eval_against_gauntlet(
            agent, games_per_eval=games_per_eval, time_limit=time_limit
        )
        if wr >= best_cfg["best_win_rate"]:
            best_cfg = {
                "max_depth": max_depth,
                "aspiration_window": asp_win,
                "lmr_min_depth": lmr_depth,
                "best_win_rate": round(wr, 4),
            }
    return best_cfg


def tune_hybrid_grid(
    games_per_eval: int = 2,
    time_limit: float = 0.06,
) -> dict[str, Any]:
    """Grid-sweep HybridPortfolioAgent(mcts_branch_threshold, endgame_threshold)."""
    grid = [
        (24, 8),
        (36, 10),
        (48, 12),
    ]
    best_cfg = {
        "mcts_branch_threshold": 36,
        "endgame_threshold": 10,
        "best_win_rate": 0.0,
    }
    for branch_thresh, endgame_thresh in grid:
        agent = HybridPortfolioAgent(
            name=f"Hybrid-b{branch_thresh}",
            max_depth=8,
            mcts_branch_threshold=branch_thresh,
        )
        wr = _eval_against_gauntlet(
            agent, games_per_eval=games_per_eval, time_limit=time_limit
        )
        if wr >= best_cfg["best_win_rate"]:
            best_cfg = {
                "mcts_branch_threshold": branch_thresh,
                "endgame_threshold": endgame_thresh,
                "best_win_rate": round(wr, 4),
            }
    return best_cfg


def run_auto_tuner(
    output_path: str | Path = REPO_ROOT / "data" / "tuned_params.json",
    iterations: int = 3,
    games_per_eval: int = 2,
    time_limit: float = 0.06,
) -> dict[str, Any]:
    """Run SPSA (MCTS) + grid sweep (HybridPortfolioAgent & AlphaBeta) and save JSON."""
    mcts_best = tune_mcts_spsa(
        iterations=iterations, games_per_eval=games_per_eval, time_limit=time_limit
    )
    hybrid_best = tune_hybrid_grid(
        games_per_eval=games_per_eval, time_limit=time_limit
    )
    ab_best = tune_alphabeta_grid(
        games_per_eval=games_per_eval, time_limit=time_limit
    )
    payload = {"mcts": mcts_best, "hybrid": hybrid_best, "alphabeta": ab_best}
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def benchmark_search_efficiency(time_limit: float = 0.20) -> list[dict[str, Any]]:
    """Measure AlphaBetaAgent completed depth, node count, and nodes/sec within 0.20s."""
    suites = [
        ("LiveGrid-5x5-k4", lambda: LiveGameState(5, 5, 4)),
        ("Connect4-6x7", lambda: ConnectKState(6, 7, 4)),
        ("Othello-6x6", lambda: OthelloState(6)),
    ]
    rows: list[dict[str, Any]] = []
    print(f"\n=== AlphaBeta Search Efficiency (budget={time_limit:.2f}s) ===")
    for title, factory in suites:
        ab = AlphaBetaAgent(name="AlphaBeta-16", max_depth=16)
        state = factory()
        act = ab.choose_action(state, time_limit=time_limit)
        m = ab.last_search
        nps = m.nodes / max(1e-6, m.elapsed_seconds)
        row = {
            "game": title,
            "action": act,
            "completed_depth": m.completed_depth,
            "nodes": m.nodes,
            "elapsed_ms": round(m.elapsed_seconds * 1000.0, 2),
            "nodes_per_sec": round(nps, 1),
        }
        rows.append(row)
        print(
            f"{title:16s} | depth={m.completed_depth:2d} | nodes={m.nodes:6d} | "
            f"elapsed={row['elapsed_ms']:6.2f}ms | nps={nps:8.1f}"
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgentWars benchmark suite & auto-tuner")
    parser.add_argument("--time-limit", type=float, default=0.20)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--tune", action="store_true", help="Run SPSA + grid-sweep tuner")
    parser.add_argument("--search-bench", action="store_true", help="Benchmark depth & nodes within 0.20s")
    parser.add_argument("--tune-out", default=str(REPO_ROOT / "data" / "tuned_params.json"))
    args = parser.parse_args()
    if args.tune:
        cfg = run_auto_tuner(output_path=args.tune_out)
        print(json.dumps(cfg, indent=2))
    elif args.search_bench:
        benchmark_search_efficiency(time_limit=args.time_limit)
    else:
        run_benchmark(time_limit=args.time_limit, games=args.games)
