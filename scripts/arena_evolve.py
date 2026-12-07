"""Multi-variant evolutionary arena tournament (inspired by Jakeschincariol/arena-skill)."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.games.isolation_arena import IsolationFullState
from scripts.benchmark_isolation import (
    bomb_rusher_bot,
    greedy_mobility_bot,
    random_bot,
    voronoi_1ply_bot,
)


def evaluate_variants(games_per_opp: int = 12, time_limit: float = 0.25) -> None:
    """Pit candidate search/depth variants against all archetypes on matched seeds."""
    opponents = [
        ("Random", random_bot),
        ("GreedyMob", greedy_mobility_bot),
        ("Voronoi1Ply", voronoi_1ply_bot),
        ("BombRusher", bomb_rusher_bot),
    ]
    variants = [
        ("Master-D1", lambda: IsolationMasterAgent(name="Master-D1", max_depth=1)),
        ("Master-D2", lambda: IsolationMasterAgent(name="Master-D2", max_depth=2)),
        ("Master-D4", lambda: IsolationMasterAgent(name="Master-D4", max_depth=4)),
    ]

    for label, factory in variants:
        agent = factory()
        w = d = l = 0
        total_ms = 0.0
        moves = 0
        for opp_idx, (_, opp_fn) in enumerate(opponents):
            for g in range(games_per_opp):
                rng = random.Random(2026 + opp_idx * 10000 + g)
                st = IsolationFullState.new_random(seed=1000 + g)
                agent.reset()
                mp = 1 if g % 2 == 0 else -1
                for _ in range(160):
                    if st.winner is not None:
                        break
                    t0 = time.perf_counter()
                    am = agent.choose_action_from_obs(
                        st.to_observation(mp), valid_actions=st.legal_actions(mp), time_limit=time_limit
                    )
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    moves += 1
                    ao = opp_fn(st.to_observation(-mp), st.legal_actions(-mp), rng)
                    st.step(am if mp == 1 else ao, ao if mp == 1 else am)
                if st.winner == mp:
                    w += 1
                elif st.winner == -mp:
                    l += 1
                else:
                    d += 1
        total_g = games_per_opp * len(opponents)
        pts = w * 3 + d
        print(
            f"{label:<12s} | {w:2d}W/{d:2d}D/{l:2d}L | Pts={pts:3d} | "
            f"Win={w / total_g * 100:5.1f}% | AvgMove={total_ms / max(1, moves):5.2f}ms"
        )


if __name__ == "__main__":
    evaluate_variants()
