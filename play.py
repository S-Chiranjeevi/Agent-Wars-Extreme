"""Official AgentWars 2026 Isolation Arena competition entry point.

Bridges the official WebSocket SDK (`client/`) to our championship
`IsolationMasterAgent` (Bayesian belief tracker + iterative-deepening simultaneous
search + exact DFS bomb escape/trap solver + ExperienceMemory).

Usage:
    TEAM_TOKEN=<your-team-token> SERVER_URL=ws://<host>:8080/ws/agent python play.py
    python -m client.profile --matches 5 --server ws://localhost:8080/ws/agent
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Iterable, Optional

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BOMB_COUNTDOWNS,
    CENTER_CELL,
    COLS,
    DELTA_TO_DIR_NAME,
    NEIGHBOR_MASKS,
    VIEW_MASKS,
    Action as InternalAction,
    IsolationObservation,
)
from client import (
    DIR_DELTAS,
    Action,
    Direction,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)

REPO_ROOT = Path(__file__).resolve().parent
LIVE_MEMORY_PATH = REPO_ROOT / "data" / "live_memory.json"
ISOLATION_BOOK_PATH = REPO_ROOT / "agentwars" / "data" / "isolation_book.json"


def _init_tournament_memory() -> ExperienceMemory:
    mem = ExperienceMemory(str(LIVE_MEMORY_PATH))
    if not LIVE_MEMORY_PATH.exists() and ISOLATION_BOOK_PATH.exists():
        mem.load(str(ISOLATION_BOOK_PATH))
    return mem


# Persistent state shared across all matches in a session.
tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "memory": _init_tournament_memory(),
}


def _load_env_defaults() -> None:
    """Load `.env` if present and map AGENTWARS_* <-> TEAM_TOKEN / SERVER_URL aliases."""
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

    if not os.environ.get("TEAM_TOKEN") and os.environ.get("AGENTWARS_API_TOKEN"):
        tok = os.environ["AGENTWARS_API_TOKEN"].strip()
        if tok and tok != "your_team_api_token_here":
            os.environ["TEAM_TOKEN"] = tok
    if not os.environ.get("SERVER_URL") and os.environ.get("AGENTWARS_SERVER_URL"):
        url = os.environ["AGENTWARS_SERVER_URL"].strip()
        if url.startswith(("ws://", "wss://")):
            os.environ["SERVER_URL"] = url


def _coords_to_mask(coords: Iterable[tuple[int, int]]) -> int:
    mask = 0
    for r, c in coords:
        if 0 <= r < 9 and 0 <= c < 9:
            mask |= 1 << (r * COLS + c)
    return mask


def _compute_turn_budget(state: TurnState, turn_timeout_ms: int) -> float:
    """Derive a strike-safe search budget in seconds from `deadline_ms` and `turn_timeout_ms`."""
    timeout_s = max(0.2, turn_timeout_ms / 1000.0)
    d_ms = state.deadline_ms
    if d_ms > 1_000_000_000_000:
        # Epoch timestamp in milliseconds
        remaining_s = max(0.05, (d_ms - time.time() * 1000.0) / 1000.0)
    elif d_ms > 0:
        remaining_s = max(0.05, d_ms / 1000.0)
    else:
        remaining_s = timeout_s
    # Keep comfortable safety margin for WebSocket latency and OS jitter
    return max(0.04, min(2.0, min(timeout_s, remaining_s) * 0.70 - 0.12))


def _filtered_legal_dirs(state: TurnState) -> list[Direction]:
    """Legal compass directions excluding any tile occupied by a placed bomb."""
    legal = state.board.legal_moves()
    if state.placed is None:
        return legal
    placed_pos = state.placed.pos
    return [
        d for d in legal if state.board.simulate_move(d) != placed_pos
    ]


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Called once when a match starts. Return per-match isolated agent state."""
    memory = tournament_state.get("memory")
    agent = IsolationMasterAgent(
        name="IsolationMaster",
        max_depth=4,
        memory=memory if isinstance(memory, ExperienceMemory) else None,
    )
    my_player = 1 if start.you == "A" else -1
    opp_start_cell = start.opp_start[0] * COLS + start.opp_start[1]
    obstacles_mask = _coords_to_mask(start.obstacles)
    try:
        warm_obs = IsolationObservation(
            turn=1,
            my_player=my_player,
            my_pos=start.pos[0] * COLS + start.pos[1],
            opp_pos=opp_start_cell,
            obstacles=obstacles_mask,
            opp_start_pos=opp_start_cell,
        )
        agent.choose_action_from_obs(warm_obs, time_limit=0.005)
        agent.reset()
    except Exception:
        pass

    return {
        "match_id": start.match_id,
        "you": start.you,
        "my_player": my_player,
        "opp_start_cell": opp_start_cell,
        "obstacles_mask": obstacles_mask,
        "turn_timeout_ms": start.turn_timeout_ms,
        "max_strikes": start.max_strikes,
        "agent": agent,
        "history": [],
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Called each turn. Return `move(direction)` or `place_bomb(countdown)`."""
    legal_dirs = _filtered_legal_dirs(state)
    if not legal_dirs:
        if state.has_bomb and state.placed is None:
            return place_bomb(2)
        all_legal = state.board.legal_moves()
        return move(all_legal[0]) if all_legal else move("N")

    my_r, my_c = state.pos
    my_pos = my_r * COLS + my_c
    dir_to_cell: dict[Direction, int] = {}
    cell_to_dir: dict[int, Direction] = {}
    valid_actions: list[InternalAction] = []
    for d in legal_dirs:
        dr, dc = DIR_DELTAS[d]
        target = (my_r + dr) * COLS + (my_c + dc)
        dir_to_cell[d] = target
        cell_to_dir[target] = d
        valid_actions.append(("move", target))

    try:
        agent: IsolationMasterAgent = match_state["agent"]
        obs = _build_obs(state, match_state)
        if len(legal_dirs) == 1 and not state.has_bomb:
            # Instant forced return, while keeping BeliefTracker updated
            agent.belief.update(obs)
            return move(legal_dirs[0])

        if state.has_bomb and state.placed is None:
            for cd in BOMB_COUNTDOWNS:
                valid_actions.append(("bomb", cd))

        budget = _compute_turn_budget(state, int(match_state.get("turn_timeout_ms", 3000)))
        chosen = agent.choose_action_from_obs(
            obs, valid_actions=valid_actions, time_limit=budget
        )
        kind, val = chosen
        if kind == "bomb" and state.has_bomb and state.placed is None and val in BOMB_COUNTDOWNS:
            match_state["history"].append(((obs.turn, obs.my_pos, obs.visible_trails), chosen, obs.my_player))
            return place_bomb(val)
        if kind == "move" and val in cell_to_dir:
            match_state["history"].append(((obs.turn, obs.my_pos, obs.visible_trails), chosen, obs.my_player))
            return move(cell_to_dir[val])
        # Derive direction by delta if needed
        tr, tc = divmod(int(val), COLS)
        d_name = DELTA_TO_DIR_NAME.get((tr - my_r, tc - my_c))
        if d_name in legal_dirs:
            return move(d_name)  # type: ignore[arg-type]
    except Exception:
        pass

    # Safe high-mobility fallback guaranteed legal
    try:
        obstacles_mask = int(match_state.get("obstacles_mask", 0))
        visible_trails = _coords_to_mask(state.trails)
        passable = ALL_CELLS_MASK & ~(obstacles_mask | visible_trails)
        best_dir = max(
            legal_dirs,
            key=lambda d: (NEIGHBOR_MASKS[dir_to_cell[d]] & passable).bit_count(),
        )
        return move(best_dir)
    except Exception:
        return move(legal_dirs[0])


def _build_obs(state: TurnState, match_state: dict[str, Any]) -> IsolationObservation:
    my_r, my_c = state.pos
    my_pos = my_r * COLS + my_c
    my_player = int(match_state["my_player"])

    # Update obstacle mask if server ever passes dynamic obstacles after blasts
    raw_obstacles = state.raw.get("obstacles") if isinstance(state.raw, dict) else None
    if isinstance(raw_obstacles, list):
        parsed_coords: list[tuple[int, int]] = []
        for p in raw_obstacles:
            try:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    parsed_coords.append((int(p[0]), int(p[1])))
                elif isinstance(p, dict):
                    r = p.get("row", p.get("r", p.get("y")))
                    c = p.get("col", p.get("c", p.get("x")))
                    if r is not None and c is not None:
                        parsed_coords.append((int(r), int(c)))
            except (TypeError, ValueError):
                continue
        obstacles_mask = _coords_to_mask(parsed_coords)
        match_state["obstacles_mask"] = obstacles_mask
    else:
        obstacles_mask = int(match_state["obstacles_mask"])

    opp_pos = (state.opp[0] * COLS + state.opp[1]) if state.opp is not None else None
    visible_trails = _coords_to_mask(state.trails)
    v_mask = VIEW_MASKS[my_pos]

    pb_cell: Optional[int] = None
    pb_pt: Optional[int] = None
    pb_cd: Optional[int] = None
    if state.placed is not None:
        pb_cell = state.placed.pos[0] * COLS + state.placed.pos[1]
        pb_pt = state.placed.pt
        pb_cd = state.placed.cd

    return IsolationObservation(
        turn=state.t,
        my_player=my_player,
        my_pos=my_pos,
        opp_pos=opp_pos,
        obstacles=obstacles_mask,
        visible_mask=v_mask,
        visible_trails=visible_trails & v_mask,
        bomb_pickup_pos=CENTER_CELL if state.pickup else None,
        bomb_owner=(my_player if state.has_bomb else 0),
        i_have_bomb=state.has_bomb,
        placed_bomb_cell=pb_cell,
        placed_bomb_placed_turn=pb_pt,
        my_bomb_countdown=pb_cd,
        opp_start_pos=int(match_state["opp_start_cell"]),
        winner=None,
    )


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Called when a match finishes. Persist learning & update W/D/L counters."""
    tournament_state["matches"] = tournament_state.get("matches", 0) + 1
    if end.is_draw:
        tournament_state["draws"] = tournament_state.get("draws", 0) + 1
        winner_int: Optional[int] = 0
    elif end.is_win:
        tournament_state["wins"] = tournament_state.get("wins", 0) + 1
        winner_int = int(match_state.get("my_player", 1))
    else:
        tournament_state["losses"] = tournament_state.get("losses", 0) + 1
        winner_int = -int(match_state.get("my_player", 1))

    agent: Optional[IsolationMasterAgent] = match_state.get("agent")
    history = match_state.get("history", [])
    if agent is not None and (getattr(agent, "_match_history", None) or history):
        agent.on_game_end([], winner_int, int(match_state.get("my_player", 1)))
        mem = tournament_state.get("memory")
        if isinstance(mem, ExperienceMemory):
            try:
                mem.prune_memory(max_entries=50_000)
                mem.save(str(LIVE_MEMORY_PATH))
            except Exception:
                pass


if __name__ == "__main__":
    _load_env_defaults()
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
