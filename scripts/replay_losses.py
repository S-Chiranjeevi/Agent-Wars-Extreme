"""Replay lost match logs into ExperienceMemory and generate Isolation Arena loss traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    COLS,
    ROWS,
    Action,
    IsolationFullState,
    cell_rc,
)
from agentwars.games.isolation_eval import voronoi_territory
from agentwars.games.live_game import normalize_player, parse_raw_state


def ingest_match_log(
    log_path: str | Path,
    memory_path: str | Path = "data/live_memory.json",
) -> int:
    """Ingest a JSON match log (`my_player`, `winner`, `turns: [{state, action, player}]`)."""
    payload = json.loads(Path(log_path).read_text(encoding="utf-8"))
    matches = payload if isinstance(payload, list) else [payload]

    mem = ExperienceMemory(str(memory_path))
    ingested = 0
    for match in matches:
        my_player = normalize_player(match["my_player"])
        raw_winner = match.get("winner")
        winner = 0 if raw_winner in (0, None) else normalize_player(raw_winner)
        history: list[tuple[Any, Any, int]] = []
        for turn in match.get("turns", []):
            state = parse_raw_state(turn["state"])
            player = normalize_player(turn.get("player", state.current_player()))
            history.append((state.state_key(), turn["action"], player))
        if history:
            mem.record_game(history, winner=winner, my_player=my_player)
            ingested += 1

    mem.prune_memory(max_entries=50_000)
    mem.save(str(memory_path))
    return ingested


def _mask_to_coords(mask: int) -> list[list[int]]:
    coords: list[list[int]] = []
    m = mask
    while m:
        lsb = m & -m
        r, c = cell_rc(lsb.bit_length() - 1)
        coords.append([r, c])
        m ^= lsb
    return coords


def render_ascii_board(st: IsolationFullState) -> str:
    """Render a 9x9 IsolationFullState board as human-readable ASCII."""
    lines: list[str] = ["  0 1 2 3 4 5 6 7 8"]
    for r in range(ROWS):
        row_chars: list[str] = []
        for c in range(COLS):
            cell = r * COLS + c
            bit = 1 << cell
            if cell == st.pos_a and cell == st.pos_b:
                ch = "X"
            elif cell == st.pos_a:
                ch = "A"
            elif cell == st.pos_b:
                ch = "B"
            elif cell == st.placed_bomb_cell:
                ch = "*"
            elif st.obstacles & bit:
                ch = "#"
            elif st.trails & bit:
                ch = "."
            elif st.bomb_pickup_active and cell == 40:
                ch = "P"
            else:
                ch = "_"
            row_chars.append(ch)
        lines.append(f"{r} " + " ".join(row_chars))
    return "\n".join(lines)


def serialize_full_state(st: IsolationFullState, master_player: int) -> dict[str, Any]:
    """Serialize exact IsolationFullState and territory metrics for JSON replay."""
    passable = ALL_CELLS_MASK & ~(st.obstacles | st.trails)
    if st.placed_bomb_cell >= 0:
        passable &= ~(1 << st.placed_bomb_cell)
    my_cell = st.pos_a if master_player == 1 else st.pos_b
    opp_cell = st.pos_b if master_player == 1 else st.pos_a
    my_vor, opp_vor, my_area, opp_area = voronoi_territory(
        1 << my_cell, 1 << opp_cell, passable | (1 << my_cell) | (1 << opp_cell)
    )
    return {
        "turn": st.turn,
        "pos_a": st.pos_a,
        "pos_b": st.pos_b,
        "pos_a_rc": list(cell_rc(st.pos_a)),
        "pos_b_rc": list(cell_rc(st.pos_b)),
        "obstacles": st.obstacles,
        "obstacles_rc": _mask_to_coords(st.obstacles),
        "trails": st.trails,
        "trails_rc": _mask_to_coords(st.trails),
        "bomb_spawn_turn": st.bomb_spawn_turn,
        "bomb_pickup_active": st.bomb_pickup_active,
        "bomb_destroyed": st.bomb_destroyed,
        "bomb_owner": st.bomb_owner,
        "placed_bomb_cell": st.placed_bomb_cell,
        "placed_bomb_owner": st.placed_bomb_owner,
        "placed_bomb_placed_turn": st.placed_bomb_placed_turn,
        "placed_bomb_blast_turn": st.placed_bomb_blast_turn,
        "winner": st.winner,
        "metrics": {
            "my_vor": my_vor,
            "opp_vor": opp_vor,
            "my_area": my_area,
            "opp_area": opp_area,
            "eval_advantage": float((my_vor - opp_vor) + 0.5 * (my_area - opp_area)),
        },
        "ascii_board": render_ascii_board(st),
    }


def find_critical_turning_point(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify the turn where master's territorial advantage dropped most sharply."""
    if not turns:
        return {}
    worst_idx = len(turns) - 1
    worst_delta = 1e18
    for idx in range(1, len(turns)):
        prev_adv = float(turns[idx - 1]["state"]["metrics"]["eval_advantage"])
        curr_adv = float(turns[idx]["state"]["metrics"]["eval_advantage"])
        delta = curr_adv - prev_adv
        if delta < worst_delta:
            worst_delta = delta
            worst_idx = idx
    tp = turns[worst_idx]
    prev_adv = float(turns[worst_idx - 1]["state"]["metrics"]["eval_advantage"]) if worst_idx > 0 else 0.0
    curr_adv = float(tp["state"]["metrics"]["eval_advantage"])
    return {
        "turn": tp["turn"],
        "delta_eval": round(curr_adv - prev_adv, 3),
        "eval_before": round(prev_adv, 3),
        "eval_after": round(curr_adv, 3),
        "master_action": tp["master_action"],
        "opp_action": tp["opp_action"],
        "board_state": tp["state"],
    }


def _json_action(act: Action) -> list[Any]:
    return [act[0], act[1]]


def dump_isolation_loss_trace(
    *,
    archetype: str,
    seed: int,
    master_player: int,
    winner: Optional[int],
    runner_mode: str,
    initial_state: IsolationFullState,
    turns: list[dict[str, Any]],
    out_dir: str | Path = "data/loss_replays",
) -> Path:
    """Dump exact turn-by-turn JSON trace and critical turning-point board state for a loss/draw."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    outcome = "draw" if winner == 0 or winner is None else "loss"
    safe_arch = archetype.replace(" ", "_").replace("/", "_")
    out_path = out_root / f"{safe_arch}_seed{seed}_p{master_player}_{outcome}.json"

    turning_point = find_critical_turning_point(turns)
    payload = {
        "archetype": archetype,
        "seed": seed,
        "master_player": master_player,
        "winner": winner,
        "outcome": outcome,
        "runner_mode": runner_mode,
        "total_turns": len(turns),
        "initial_state": serialize_full_state(initial_state, master_player),
        "critical_turning_point": turning_point,
        "turns": turns,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def record_turn_entry(
    *,
    st_before: IsolationFullState,
    master_player: int,
    act_m: Action,
    act_opp: Action,
    elapsed_ms: float,
) -> dict[str, Any]:
    """Build a single serializable turn record for Isolation loss traces."""
    return {
        "turn": st_before.turn,
        "master_action": _json_action(act_m),
        "opp_action": _json_action(act_opp),
        "elapsed_ms": round(elapsed_ms, 3),
        "state": serialize_full_state(st_before, master_player),
    }


def replay_loss_file(trace_path: str | Path, time_limit: float = 0.25) -> dict[str, Any]:
    """Re-run a recorded loss trace with the current IsolationMasterAgent against logged opp moves."""
    data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    init = data["initial_state"]
    master_player = int(data["master_player"])
    st = IsolationFullState(
        turn=int(init["turn"]),
        pos_a=int(init["pos_a"]),
        pos_b=int(init["pos_b"]),
        obstacles=int(init["obstacles"]),
        trails=int(init["trails"]),
        bomb_spawn_turn=int(init["bomb_spawn_turn"]),
        bomb_pickup_active=bool(init["bomb_pickup_active"]),
        bomb_destroyed=bool(init["bomb_destroyed"]),
        bomb_owner=int(init["bomb_owner"]),
    )
    agent = IsolationMasterAgent()
    agent.reset()

    turns = data.get("turns", [])
    diverged_turn: Optional[int] = None
    for idx, t_rec in enumerate(turns):
        if st.winner is not None:
            break
        st.begin_turn()
        obs_m = st.to_observation(master_player)
        legal_m = st.legal_actions(master_player)
        act_m = agent.choose_action_from_obs(obs_m, valid_actions=legal_m, time_limit=time_limit)
        logged_m = (str(t_rec["master_action"][0]), int(t_rec["master_action"][1]))
        if diverged_turn is None and act_m != logged_m:
            diverged_turn = st.turn

        opp_act_raw = t_rec["opp_action"]
        act_opp: Action = (str(opp_act_raw[0]), int(opp_act_raw[1]))
        legal_opp = st.legal_actions(-master_player)
        if act_opp not in legal_opp and legal_opp:
            act_opp = legal_opp[0]

        if master_player == 1:
            st.step(act_m, act_opp)
        else:
            st.step(act_opp, act_m)

    return {
        "file": str(trace_path),
        "archetype": data.get("archetype"),
        "seed": data.get("seed"),
        "original_outcome": data.get("outcome"),
        "replay_winner": st.winner,
        "fixed": st.winner == master_player,
        "diverged_turn": diverged_turn,
        "critical_turning_point_turn": data.get("critical_turning_point", {}).get("turn"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay Isolation loss traces or ingest live match logs into ExperienceMemory"
    )
    parser.add_argument("log_file", nargs="?", help="Path to ExperienceMemory JSON match log file")
    parser.add_argument("--memory", default="data/live_memory.json")
    parser.add_argument("--replay", help="Replay a single Isolation loss-trace JSON file")
    parser.add_argument("--replay-dir", help="Replay all Isolation loss-trace JSON files in directory")
    parser.add_argument("--time-limit", type=float, default=0.25)
    args = parser.parse_args()

    if args.replay:
        res = replay_loss_file(args.replay, time_limit=args.time_limit)
        print(json.dumps(res, indent=2))
    elif args.replay_dir:
        files = sorted(Path(args.replay_dir).glob("*.json"))
        summary = [replay_loss_file(f, time_limit=args.time_limit) for f in files]
        fixed = sum(1 for r in summary if r["fixed"])
        print(f"Replayed {len(summary)} loss/draw traces: {fixed} fixed vs logged opponent lines")
        for r in summary:
            print(
                f"  {Path(r['file']).name}: orig={r['original_outcome']} -> "
                f"replay_winner={r['replay_winner']} (diverged@T{r['diverged_turn']}, "
                f"tp@T{r['critical_turning_point_turn']})"
            )
    elif args.log_file:
        count = ingest_match_log(args.log_file, args.memory)
        print(f"Ingested {count} match(es) into {args.memory}")
    else:
        parser.print_help()
