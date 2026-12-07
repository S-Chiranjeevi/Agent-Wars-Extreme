"""Multi-Archetype Fog-of-War Tournament Benchmark for Isolation Arena."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    Action,
    IsolationFullState,
    IsolationObservation,
    chebyshev_dist,
)
from agentwars.games.isolation_eval import voronoi_territory


def random_bot(obs: IsolationObservation, legal: list[Action], rng: random.Random) -> Action:
    return rng.choice(legal)


def greedy_mobility_bot(obs: IsolationObservation, legal: list[Action], rng: random.Random) -> Action:
    """Fast 1-ply greedy mobility baseline."""
    passable = ALL_CELLS_MASK & ~(obs.obstacles | obs.visible_trails)
    best = legal[0]
    best_deg = -1
    shuffled = list(legal)
    rng.shuffle(shuffled)
    for act in shuffled:
        if act[0] != "move":
            continue
        deg = (NEIGHBOR_MASKS[act[1]] & passable).bit_count()
        if deg > best_deg:
            best_deg = deg
            best = act
    return best


def voronoi_1ply_bot(obs: IsolationObservation, legal: list[Action], rng: random.Random) -> Action:
    """Stronger 1-ply Voronoi territory + center control + bomb-avoidance baseline."""
    passable = ALL_CELLS_MASK & ~(obs.obstacles | obs.visible_trails | (1 << obs.my_pos))
    if obs.placed_bomb_cell is not None:
        passable &= ~(1 << obs.placed_bomb_cell)
    opp = obs.opp_pos if obs.opp_pos is not None else obs.opp_start_pos

    best = legal[0]
    best_score = -1e18
    for act in legal:
        if act[0] != "move":
            continue
        tgt = act[1]
        my_vor, opp_vor, my_area, _ = voronoi_territory(
            1 << tgt, 1 << opp, passable | (1 << opp)
        )
        deg = (NEIGHBOR_MASKS[tgt] & passable).bit_count()
        sc = 10.0 * (my_vor - opp_vor) + 4.0 * my_area + 3.0 * deg
        if obs.bomb_pickup_pos == CENTER_CELL:
            sc += 5.0 * (8 - chebyshev_dist(tgt, CENTER_CELL))
        if obs.placed_bomb_cell is not None and obs.placed_bomb_placed_turn is not None:
            if (obs.turn - obs.placed_bomb_placed_turn) >= 1 and (
                BLAST_MASKS[obs.placed_bomb_cell] & (1 << tgt)
            ):
                sc -= 200.0
        if sc > best_score:
            best_score = sc
            best = act
    return best


def bomb_rusher_bot(obs: IsolationObservation, legal: list[Action], rng: random.Random) -> Action:
    """Aggressive pickup rusher + close-range bomb trapper."""
    if obs.i_have_bomb and obs.opp_pos is not None and chebyshev_dist(obs.my_pos, obs.opp_pos) <= 2:
        for act in legal:
            if act == ("bomb", 2):
                return act
    if obs.bomb_pickup_pos == CENTER_CELL:
        move_acts = [a for a in legal if a[0] == "move"]
        if move_acts:
            return min(move_acts, key=lambda a: chebyshev_dist(a[1], CENTER_CELL))
    return greedy_mobility_bot(obs, legal, rng)


ARCHETYPES = {
    "Random": random_bot,
    "GreedyMob": greedy_mobility_bot,
    "Voronoi1Ply": voronoi_1ply_bot,
    "BombRusher": bomb_rusher_bot,
}


def run_benchmark(games_per_archetype: int = 20, time_limit: float = 0.25) -> dict[str, dict[str, float]]:
    book_path = REPO_ROOT / "agentwars" / "data" / "isolation_book.json"
    memory = ExperienceMemory(str(book_path)) if book_path.exists() else ExperienceMemory()
    master = IsolationMasterAgent(memory=memory)
    results: dict[str, dict[str, float]] = {}

    total_w = 0
    total_d = 0
    total_l = 0
    total_ms = 0.0
    max_ms = 0.0
    total_moves = 0

    for arch_idx, (name, opp_fn) in enumerate(ARCHETYPES.items()):
        w = d = l = 0
        arch_ms = 0.0
        arch_max = 0.0
        arch_moves = 0
        for g in range(games_per_archetype):
            rng = random.Random(2026 + arch_idx * 10000 + g)
            st = IsolationFullState.new_random(seed=1000 + g)
            master.reset()
            master_player = 1 if g % 2 == 0 else -1

            for _ in range(160):
                if st.winner is not None:
                    break
                obs_m = st.to_observation(master_player)
                legal_m = st.legal_actions(master_player)
                t0 = time.perf_counter()
                act_m = master.choose_action_from_obs(
                    obs_m, valid_actions=legal_m, time_limit=time_limit
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                arch_ms += elapsed_ms
                arch_max = max(arch_max, elapsed_ms)
                arch_moves += 1

                obs_opp = st.to_observation(-master_player)
                legal_opp = st.legal_actions(-master_player)
                act_opp = opp_fn(obs_opp, legal_opp, rng)

                if master_player == 1:
                    st.step(act_m, act_opp)
                else:
                    st.step(act_opp, act_m)

            if st.winner == master_player:
                w += 1
            elif st.winner == -master_player:
                l += 1
            else:
                d += 1

        total_w += w
        total_d += d
        total_l += l
        total_ms += arch_ms
        max_ms = max(max_ms, arch_max)
        total_moves += arch_moves
        wr = w / games_per_archetype * 100.0
        avg_m = arch_ms / max(1, arch_moves)
        results[name] = {
            "wins": w,
            "draws": d,
            "losses": l,
            "win_rate": wr,
            "avg_ms": avg_m,
            "max_ms": arch_max,
        }
        print(
            f"  vs {name:<12s}: {w:2d}W / {d:2d}D / {l:2d}L | "
            f"WinRate={wr:5.1f}% | Avg={avg_m:5.2f}ms | Max={arch_max:6.2f}ms"
        )

    total_games = games_per_archetype * len(ARCHETYPES)
    print(
        f"TOTAL ({total_games} games): {total_w}W / {total_d}D / {total_l}L | "
        f"WinRate={total_w / total_games * 100:.1f}% | "
        f"Avg={total_ms / max(1, total_moves):.2f}ms | Max={max_ms:.2f}ms"
    )
    return results


if __name__ == "__main__":
    run_benchmark()
