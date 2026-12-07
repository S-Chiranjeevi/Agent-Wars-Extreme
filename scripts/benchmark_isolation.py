"""100-Game Multi-Tier Isolation League Benchmark & Loss-Replay Collector."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent, _simulate_simultaneous_step
from agentwars.core.memory import ExperienceMemory
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    Action,
    IsolationArenaState,
    IsolationFullState,
    IsolationObservation,
    cell_rc,
    chebyshev_dist,
    parse_isolation_raw_state,
)
from agentwars.games.isolation_eval import evaluate_isolation_state, voronoi_territory
from agentwars.sdk_adapter import CompetitionRunner
from scripts.replay_losses import dump_isolation_loss_trace, record_turn_entry


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(len(sorted_vals) * pct / 100.0)))
    return sorted_vals[idx]


def _mask_to_coords(mask: int) -> list[list[int]]:
    out: list[list[int]] = []
    m = mask
    while m:
        lsb = m & -m
        r, c = cell_rc(lsb.bit_length() - 1)
        out.append([r, c])
        m ^= lsb
    return out


def obs_to_raw_state(obs: IsolationObservation) -> dict[str, Any]:
    """Convert an IsolationObservation into a standard competition SDK raw_state dict."""
    bomb_payload: dict[str, Any] = {
        "pickup_active": obs.bomb_pickup_pos is not None,
        "owner": obs.bomb_owner,
    }
    if obs.placed_bomb_cell is not None:
        bomb_payload["placed_cell"] = list(cell_rc(obs.placed_bomb_cell))
        bomb_payload["placed_turn"] = obs.placed_bomb_placed_turn
        if obs.my_bomb_countdown is not None:
            bomb_payload["countdown"] = obs.my_bomb_countdown

    return {
        "turn": obs.turn,
        "my_player": obs.my_player,
        "my_pos": list(cell_rc(obs.my_pos)),
        "opp_pos": list(cell_rc(obs.opp_pos)) if obs.opp_pos is not None else None,
        "opp_start": list(cell_rc(obs.opp_start_pos)),
        "obstacles": _mask_to_coords(obs.obstacles),
        "trails": _mask_to_coords(obs.visible_trails),
        "bomb_pickup_pos": list(cell_rc(obs.bomb_pickup_pos)) if obs.bomb_pickup_pos is not None else None,
        "bomb_owner": obs.bomb_owner,
        "placed_bomb_cell": list(cell_rc(obs.placed_bomb_cell)) if obs.placed_bomb_cell is not None else None,
        "placed_bomb_placed_turn": obs.placed_bomb_placed_turn,
        "my_bomb_countdown": obs.my_bomb_countdown,
        "bomb": bomb_payload,
    }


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


def _state_from_obs(obs: IsolationObservation) -> IsolationArenaState:
    opp = obs.opp_pos if obs.opp_pos is not None else obs.opp_start_pos
    pos_a = obs.my_pos if obs.my_player == 1 else opp
    pos_b = obs.my_pos if obs.my_player == -1 else opp
    pb_cell = obs.placed_bomb_cell if obs.placed_bomb_cell is not None else -1
    pb_placed = obs.placed_bomb_placed_turn if obs.placed_bomb_placed_turn is not None else -1
    pb_blast = (
        pb_placed + obs.my_bomb_countdown
        if (pb_cell >= 0 and pb_placed >= 0 and obs.my_bomb_countdown is not None)
        else -1
    )
    return IsolationArenaState(
        turn=obs.turn,
        pos_a=pos_a,
        pos_b=pos_b,
        obstacles=obs.obstacles,
        trails=obs.visible_trails,
        bomb_owner=obs.bomb_owner,
        bomb_pickup_active=(obs.bomb_pickup_pos is not None),
        placed_bomb_cell=pb_cell,
        placed_bomb_owner=obs.my_player if obs.my_bomb_countdown is not None else (-obs.my_player if pb_cell >= 0 else 0),
        placed_bomb_placed_turn=pb_placed,
        placed_bomb_blast_turn=pb_blast,
        player=obs.my_player,
        winner=obs.winner,
        my_player=obs.my_player,
    )


def _maximin_search_eval(st: IsolationArenaState, player: int, depth: int) -> float:
    if st.is_terminal():
        w = st.winner()
        if w == player:
            return 100_000.0
        if w == -player:
            return -100_000.0
        return 0.0
    if depth <= 0:
        return evaluate_isolation_state(st, player)

    my_pos = st.pos_a if player == 1 else st.pos_b
    opp_pos = st.pos_b if player == 1 else st.pos_a
    my_moves = [
        ("move", idx)
        for idx in range(81)
        if (NEIGHBOR_MASKS[my_pos] & ~st._blocked_for(player)) & (1 << idx)
    ]
    opp_moves = [
        ("move", idx)
        for idx in range(81)
        if (NEIGHBOR_MASKS[opp_pos] & ~st._blocked_for(-player)) & (1 << idx)
    ]
    if not my_moves and not opp_moves:
        return 0.0
    if not my_moves:
        return -100_000.0
    if not opp_moves:
        return 100_000.0

    my_moves = st.order_actions(my_moves)[:4]
    opp_moves = opp_moves[:4]
    best = -1e18
    for ma in my_moves:
        worst = 1e18
        for oa in opp_moves:
            nxt = _simulate_simultaneous_step(st, player, ma, oa)
            v = _maximin_search_eval(nxt, player, depth - 1)
            if v < worst:
                worst = v
            if worst < best - 2000.0:
                break
        if worst > best:
            best = worst
    return best


def voronoi_2ply_bot(obs: IsolationObservation, legal: list[Action], rng: random.Random) -> Action:
    """2-ply simultaneous maximin + Voronoi territory opponent."""
    move_acts = [a for a in legal if a[0] == "move"]
    if not move_acts:
        return legal[0]
    if obs.opp_pos is None:
        return voronoi_1ply_bot(obs, legal, rng)

    st = _state_from_obs(obs)
    player = obs.my_player
    opp_pos = obs.opp_pos
    opp_moves: list[Action] = []
    m = NEIGHBOR_MASKS[opp_pos] & ~st._blocked_for(-player)
    while m:
        lsb = m & -m
        opp_moves.append(("move", lsb.bit_length() - 1))
        m ^= lsb
    if not opp_moves:
        return move_acts[0]

    ordered = st.order_actions(move_acts)[:5]
    best_act = ordered[0]
    best_val = -1e18
    for ma in ordered:
        worst = 1e18
        total = 0.0
        for oa in opp_moves[:5]:
            nxt = _simulate_simultaneous_step(st, player, ma, oa)
            val = _maximin_search_eval(nxt, player, depth=1)
            if val < worst:
                worst = val
            total += val
        row = 0.7 * worst + 0.3 * (total / len(opp_moves[:5]))
        if row > best_val:
            best_val = row
            best_act = ma
    return best_act


def bomb_rusher_bot(obs: IsolationObservation, legal: list[Action], rng: random.Random) -> Action:
    """Aggressive (4,4) pickup rusher + close-range bomb trapper."""
    if obs.i_have_bomb and obs.opp_pos is not None and chebyshev_dist(obs.my_pos, obs.opp_pos) <= 2:
        for cd in (2, 3):
            if ("bomb", cd) in legal:
                return ("bomb", cd)
    if obs.bomb_pickup_pos == CENTER_CELL:
        move_acts = [a for a in legal if a[0] == "move"]
        if move_acts:
            return min(move_acts, key=lambda a: chebyshev_dist(a[1], CENTER_CELL))
    return greedy_mobility_bot(obs, legal, rng)


def alphabeta_fullinfo_bot(
    st_full: IsolationFullState,
    opp_player: int,
    legal: list[Action],
    rng: random.Random,
) -> Action:
    """Cheating oracle benchmark with complete full-board trail & opponent knowledge."""
    move_acts = [a for a in legal if a[0] == "move"]
    if not move_acts:
        return legal[0]

    pb_blast = st_full.placed_bomb_blast_turn if st_full.placed_bomb_cell >= 0 else -1
    arena_st = IsolationArenaState(
        turn=st_full.turn,
        pos_a=st_full.pos_a,
        pos_b=st_full.pos_b,
        obstacles=st_full.obstacles,
        trails=st_full.trails,
        bomb_owner=st_full.bomb_owner,
        bomb_pickup_active=st_full.bomb_pickup_active,
        placed_bomb_cell=st_full.placed_bomb_cell,
        placed_bomb_owner=st_full.placed_bomb_owner,
        placed_bomb_placed_turn=st_full.placed_bomb_placed_turn,
        placed_bomb_blast_turn=pb_blast,
        player=opp_player,
        winner=st_full.winner,
        my_player=opp_player,
    )
    my_pos = st_full.pos_a if -opp_player == 1 else st_full.pos_b
    master_moves: list[Action] = []
    m = NEIGHBOR_MASKS[my_pos] & ~arena_st._blocked_for(-opp_player)
    while m:
        lsb = m & -m
        master_moves.append(("move", lsb.bit_length() - 1))
        m ^= lsb
    if not master_moves:
        return move_acts[0]

    ordered_opp = arena_st.order_actions(move_acts)[:5]
    best_act = ordered_opp[0]
    best_val = -1e18
    for oa in ordered_opp:
        worst = 1e18
        total = 0.0
        for ma in master_moves[:5]:
            nxt = _simulate_simultaneous_step(arena_st, opp_player, oa, ma)
            val = _maximin_search_eval(nxt, opp_player, depth=1)
            if val < worst:
                worst = val
            total += val
        row = 0.72 * worst + 0.28 * (total / len(master_moves[:5]))
        if oa[1] == CENTER_CELL and st_full.bomb_pickup_active:
            row += 22.0
        if row > best_val:
            best_val = row
            best_act = oa
    return best_act


ARCHETYPES: dict[str, tuple[str, Callable[..., Action]]] = {
    "Random": ("obs", random_bot),
    "GreedyMobility": ("obs", greedy_mobility_bot),
    "Voronoi-2Ply": ("obs", voronoi_2ply_bot),
    "BombRusher": ("obs", bomb_rusher_bot),
    "AlphaBeta-FullInfo": ("full", alphabeta_fullinfo_bot),
}


def run_benchmark(
    games_per_archetype: int = 20,
    time_limit: float = 0.25,
    dump_losses: bool = True,
    loss_dir: str | Path = "data/loss_replays",
    runner_games_per_tier: int = 2,
) -> dict[str, dict[str, float]]:
    """Run the 100-game 5-tier league across obs and CompetitionRunner paths."""
    book_path = REPO_ROOT / "agentwars" / "data" / "isolation_book.json"
    memory = ExperienceMemory(str(book_path)) if book_path.exists() else ExperienceMemory()
    master = IsolationMasterAgent(memory=memory)
    runner = CompetitionRunner(
        parser=parse_isolation_raw_state,
        agent=IsolationMasterAgent(memory=memory),
        time_limit=time_limit,
        hard_timeout_slack=0.35,
        match_log_dir=None,
    )
    results: dict[str, dict[str, float]] = {}

    total_w = 0
    total_d = 0
    total_l = 0
    total_bombs = 0
    all_latencies: list[float] = []
    dumped_paths: list[Path] = []

    try:
        for arch_idx, (name, (mode, opp_fn)) in enumerate(ARCHETYPES.items()):
            w = d = l = 0
            bombs_placed = 0
            arch_latencies: list[float] = []

            for g in range(games_per_archetype):
                rng = random.Random(2026 + arch_idx * 10000 + g)
                seed = 1000 + g
                st = IsolationFullState.new_random(seed=seed)
                initial_snapshot = IsolationFullState(
                    turn=st.turn,
                    pos_a=st.pos_a,
                    pos_b=st.pos_b,
                    obstacles=st.obstacles,
                    trails=st.trails,
                    bomb_spawn_turn=st.bomb_spawn_turn,
                    bomb_pickup_active=st.bomb_pickup_active,
                    bomb_destroyed=st.bomb_destroyed,
                    bomb_owner=st.bomb_owner,
                )
                master_player = 1 if g % 2 == 0 else -1
                use_runner = g >= max(0, games_per_archetype - runner_games_per_tier)
                match_id = f"{name}-{g}"
                if use_runner:
                    runner.reset_match(my_player=master_player, match_id=match_id)
                else:
                    master.reset()

                turn_logs: list[dict[str, Any]] = []
                for _ in range(160):
                    if st.winner is not None:
                        break
                    st.begin_turn()
                    st_before = IsolationFullState(
                        turn=st.turn,
                        pos_a=st.pos_a,
                        pos_b=st.pos_b,
                        obstacles=st.obstacles,
                        trails=st.trails,
                        bomb_spawn_turn=st.bomb_spawn_turn,
                        bomb_pickup_active=st.bomb_pickup_active,
                        bomb_destroyed=st.bomb_destroyed,
                        bomb_owner=st.bomb_owner,
                        placed_bomb_cell=st.placed_bomb_cell,
                        placed_bomb_owner=st.placed_bomb_owner,
                        placed_bomb_placed_turn=st.placed_bomb_placed_turn,
                        placed_bomb_blast_turn=st.placed_bomb_blast_turn,
                        winner=st.winner,
                    )
                    obs_m = st.to_observation(master_player)
                    legal_m = st.legal_actions(master_player)

                    t0 = time.perf_counter()
                    if use_runner:
                        raw = obs_to_raw_state(obs_m)
                        # Also exercise parse_isolation_raw_state -> choose_action on Turn 1
                        if st.turn == 1:
                            parsed = parse_isolation_raw_state(raw)
                            _ = master.choose_action(parsed, valid_actions=legal_m, time_limit=time_limit)
                        act_m = runner.play(raw, valid_actions=legal_m, match_id=match_id)
                    else:
                        act_m = master.choose_action_from_obs(
                            obs_m, valid_actions=legal_m, time_limit=time_limit
                        )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    arch_latencies.append(elapsed_ms)
                    if act_m[0] == "bomb":
                        bombs_placed += 1

                    legal_opp = st.legal_actions(-master_player)
                    if mode == "full":
                        act_opp = opp_fn(st, -master_player, legal_opp, rng)
                    else:
                        obs_opp = st.to_observation(-master_player)
                        act_opp = opp_fn(obs_opp, legal_opp, rng)

                    if dump_losses:
                        turn_logs.append(
                            record_turn_entry(
                                st_before=st_before,
                                master_player=master_player,
                                act_m=act_m,
                                act_opp=act_opp,
                                elapsed_ms=elapsed_ms,
                            )
                        )

                    if master_player == 1:
                        st.step(act_m, act_opp)
                    else:
                        st.step(act_opp, act_m)

                if st.winner == master_player:
                    w += 1
                else:
                    if st.winner == -master_player:
                        l += 1
                    else:
                        d += 1
                    if dump_losses and turn_logs:
                        p = dump_isolation_loss_trace(
                            archetype=name,
                            seed=seed,
                            master_player=master_player,
                            winner=st.winner,
                            runner_mode="CompetitionRunner" if use_runner else "choose_action_from_obs",
                            initial_state=initial_snapshot,
                            turns=turn_logs,
                            out_dir=loss_dir,
                        )
                        dumped_paths.append(p)

            total_w += w
            total_d += d
            total_l += l
            total_bombs += bombs_placed
            all_latencies.extend(arch_latencies)

            sorted_lat = sorted(arch_latencies)
            avg_m = sum(arch_latencies) / max(1, len(arch_latencies))
            p95_m = _percentile(sorted_lat, 95.0)
            p99_m = _percentile(sorted_lat, 99.0)
            max_m = sorted_lat[-1] if sorted_lat else 0.0
            wr = w / max(1, games_per_archetype) * 100.0

            results[name] = {
                "wins": float(w),
                "draws": float(d),
                "losses": float(l),
                "win_rate": wr,
                "avg_ms": avg_m,
                "p95_ms": p95_m,
                "p99_ms": p99_m,
                "max_ms": max_m,
                "bombs_placed": float(bombs_placed),
            }
            print(
                f"  vs {name:<19s}: {w:2d}W / {d:2d}D / {l:2d}L | "
                f"WinRate={wr:5.1f}% | Avg={avg_m:5.2f}ms | p95={p95_m:5.2f}ms | "
                f"p99={p99_m:6.2f}ms | Bombs={bombs_placed:2d}"
            )
    finally:
        runner.close()

    total_games = games_per_archetype * len(ARCHETYPES)
    sorted_all = sorted(all_latencies)
    overall_avg = sum(all_latencies) / max(1, len(all_latencies))
    overall_p95 = _percentile(sorted_all, 95.0)
    overall_p99 = _percentile(sorted_all, 99.0)
    overall_max = sorted_all[-1] if sorted_all else 0.0
    print(
        f"TOTAL ({total_games} games): {total_w}W / {total_d}D / {total_l}L | "
        f"WinRate={total_w / max(1, total_games) * 100:.1f}% | "
        f"Avg={overall_avg:.2f}ms | p95={overall_p95:.2f}ms | p99={overall_p99:.2f}ms | "
        f"Max={overall_max:.2f}ms | Bombs={total_bombs}"
    )
    if dump_losses:
        print(f"Dumped {len(dumped_paths)} loss/draw traces to {loss_dir}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 100-game Multi-Tier Isolation League benchmark")
    parser.add_argument("--games", type=int, default=20, help="Games per tier (default 20 => 100 total)")
    parser.add_argument("--time-limit", type=float, default=0.25)
    parser.add_argument("--no-dump-losses", action="store_true")
    parser.add_argument("--loss-dir", default="data/loss_replays")
    args = parser.parse_args()
    run_benchmark(
        games_per_archetype=args.games,
        time_limit=args.time_limit,
        dump_losses=not args.no_dump_losses,
        loss_dir=args.loss_dir,
    )
