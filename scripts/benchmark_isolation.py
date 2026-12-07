"""Local Fog-of-War Tournament Benchmark for Isolation Arena."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    NEIGHBOR_MASKS,
    Action,
    IsolationFullState,
    IsolationObservation,
)


def greedy_mobility_bot(obs: IsolationObservation, legal: list[Action]) -> Action:
    """Fast 1-ply greedy mobility baseline."""
    passable = ALL_CELLS_MASK & ~(obs.obstacles | obs.visible_trails)
    best = legal[0]
    best_deg = -1
    for act in legal:
        if act[0] != "move":
            continue
        deg = (NEIGHBOR_MASKS[act[1]] & passable).bit_count()
        if deg > best_deg:
            best_deg = deg
            best = act
    return best


def run_benchmark(games: int = 40) -> None:
    rng = random.Random(2026)
    master = IsolationMasterAgent()
    wins = 0
    losses = 0
    draws = 0
    total_ms = 0.0
    total_moves = 0

    for g in range(games):
        st = IsolationFullState.new_random(seed=500 + g)
        master.reset()
        master_player = 1 if g % 2 == 0 else -1

        for _ in range(150):
            if st.winner is not None:
                break
            obs_m = st.to_observation(master_player)
            legal_m = st.legal_actions(master_player)
            t0 = time.perf_counter()
            act_m = master.choose_action_from_obs(obs_m, valid_actions=legal_m, time_limit=0.5)
            total_ms += (time.perf_counter() - t0) * 1000.0
            total_moves += 1

            obs_opp = st.to_observation(-master_player)
            legal_opp = st.legal_actions(-master_player)
            if g % 4 == 0:
                act_opp = rng.choice(legal_opp)
            else:
                act_opp = greedy_mobility_bot(obs_opp, legal_opp)

            if master_player == 1:
                st.step(act_m, act_opp)
            else:
                st.step(act_opp, act_m)

        if st.winner == master_player:
            wins += 1
        elif st.winner == -master_player:
            losses += 1
        else:
            draws += 1

    avg_ms = total_ms / max(1, total_moves)
    print(
        f"Isolation Arena Gauntlet ({games} games): "
        f"{wins}W / {draws}D / {losses}L | "
        f"WinRate={wins / games * 100:.1f}% | AvgMove={avg_ms:.2f}ms"
    )


if __name__ == "__main__":
    run_benchmark()
