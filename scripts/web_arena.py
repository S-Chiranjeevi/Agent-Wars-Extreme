"""Interactive Browser Competition Arena for AgentWars 2026.

Run `python scripts/web_arena.py` and open http://127.0.0.1:8765 to run
multi-game tournaments, inspect live boards & latency, and watch
ExperienceMemory learn from mistakes across rounds.
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.arena import run_arena
from agentwars.core.base import BaseAgent, GameState
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    IsolationFullState,
    chebyshev_dist,
)
from agentwars.games.isolation_eval import voronoi_territory
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState

MEMORY_PATH = str(REPO_ROOT / "data" / "live_memory.json")
ISOLATION_BOOK_PATH = REPO_ROOT / "agentwars" / "data" / "isolation_book.json"
SHARED_MEMORY = ExperienceMemory(MEMORY_PATH)
if not Path(MEMORY_PATH).exists() and ISOLATION_BOOK_PATH.exists():
    SHARED_MEMORY.load(str(ISOLATION_BOOK_PATH))

ELO_RATINGS: dict[str, float] = {
    "ChampionAB": 1200.0,
    "SparringAB-6": 1200.0,
    "MCTS-Bot": 1200.0,
    "Greedy-Bot": 1200.0,
    "Random-Bot": 1200.0,
}
MATCH_HISTORY: list[dict[str, Any]] = []
_COMPETITION_LOCK = threading.Lock()
_MAX_REQUEST_BYTES = 16 * 1024


def _parse_http_authority(authority: str) -> tuple[str, int] | None:
    """Parse Host/Origin authorities while rejecting userinfo and path syntax."""
    if not authority or any(char.isspace() for char in authority):
        return None
    try:
        parsed = urlsplit("//" + authority)
        if parsed.path or parsed.query or parsed.fragment or parsed.username is not None:
            return None
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not hostname:
        return None
    return hostname.lower().rstrip("."), port if port is not None else 80


def _request_host_allowed(host_header: str, allow_remote: bool) -> bool:
    """Restrict the default server to loopback, including correctly parsed IPv6."""
    authority = _parse_http_authority(host_header)
    if authority is None:
        return False
    if allow_remote:
        return True
    hostname = authority[0]
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _request_is_authorized(authorization: str, allow_remote: bool, expected_token: str) -> bool:
    """Require constant-time Bearer authentication when remote mode is enabled."""
    if not allow_remote:
        return True
    parts = authorization.split()
    return (
        len(parts) == 2
        and parts[0].lower() == "bearer"
        and bool(expected_token)
        and hmac.compare_digest(parts[1], expected_token)
    )


def _update_elo(ra: float, rb: float, score_a: float, k: float = 32.0) -> tuple[float, float]:
    expected_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    delta = k * (score_a - expected_a)
    return ra + delta, rb - delta

GAME_SPECS = {
    "isolation9": {"label": "Isolation Arena (9x9 Fog + Bomb)", "rows": 9, "cols": 9, "factory": lambda: IsolationFullState.new_random()},
    "live3": {"label": "Grid 3x3 (k=3)", "rows": 3, "cols": 3, "factory": lambda: LiveGameState(3, 3, 3)},
    "live5": {"label": "Grid 5x5 (k=4)", "rows": 5, "cols": 5, "factory": lambda: LiveGameState(5, 5, 4)},
    "gomoku9": {"label": "Gomoku 9x9 (k=5)", "rows": 9, "cols": 9, "factory": lambda: LiveGameState(9, 9, 5)},
    "connect4": {"label": "Connect-4 (6x7)", "rows": 6, "cols": 7, "factory": lambda: ConnectKState(6, 7, 4)},
    "connect7": {"label": "Connect-7 (7x9, k=5)", "rows": 7, "cols": 9, "factory": lambda: ConnectKState(7, 9, 5)},
    "othello": {"label": "Othello (6x6)", "rows": 6, "cols": 6, "factory": lambda: OthelloState(6)},
    "breakthrough": {"label": "Breakthrough (6x6 Chess-Lite)", "rows": 6, "cols": 6, "factory": lambda: BreakthroughState(6, 6)},
    "dotsboxes": {"label": "Dots & Boxes (3x3)", "rows": 4, "cols": 6, "factory": lambda: DotsAndBoxesState(3, 3)},
    "mancala": {"label": "Mancala (6 pits)", "rows": 2, "cols": 7, "factory": lambda: MancalaState()},
    "nim": {"label": "Nim Heaps (3,5,7)", "rows": 3, "cols": 7, "factory": lambda: NimState((3, 5, 7))},
}


def _snapshot_board(state: GameState) -> list[int]:
    if hasattr(state, "board"):
        return list(getattr(state, "board"))
    if isinstance(state, DotsAndBoxesState):
        return list(state.edges)
    if isinstance(state, MancalaState):
        return [1 if x > 0 else 0 for x in state.pits]
    if isinstance(state, NimState):
        cells: list[int] = []
        for h in state.heaps:
            cells.extend([1] * h + [0] * (7 - h))
        return cells
    return []


def make_agent(kind: str, memory: ExperienceMemory) -> BaseAgent:
    if kind == "champion":
        return AlphaBetaAgent(name="ChampionAB", max_depth=16, memory=memory)
    if kind == "elite8":
        return AlphaBetaAgent(name="EliteAB-8", max_depth=8)
    if kind == "sparring":
        return AlphaBetaAgent(name="SparringAB-6", max_depth=6)
    if kind == "mcts":
        return MCTSAgent(name="MCTS-Bot", seed=17)
    if kind == "greedy":
        return GreedyHeuristicAgent(name="Greedy-Bot")
    return RandomAgent(name="Random-Bot", seed=99)


def play_visual_sample(game_key: str, opp_kind: str, time_limit: float) -> dict[str, Any]:
    spec = GAME_SPECS[game_key]
    state: GameState = spec["factory"]()
    champ = make_agent("champion", SHARED_MEMORY)
    opp = make_agent(opp_kind, SHARED_MEMORY)
    history = []
    frames = [{"board": _snapshot_board(state), "player": state.current_player(), "move": None, "ms": 0.0}]

    while not state.is_terminal():
        p = state.current_player()
        valid = state.legal_actions()
        agent = champ if p == 1 else opp
        t0 = time.perf_counter()
        move = agent.choose_action(state, valid_actions=valid, time_limit=time_limit)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        history.append((state.state_key(), move, p))
        state = state.apply_action(move)
        frames.append({"board": _snapshot_board(state), "player": p, "move": move, "ms": ms})

    winner = state.winner()
    champ.on_game_end(history, winner, 1)
    SHARED_MEMORY.prune_memory(50_000)
    SHARED_MEMORY.save(MEMORY_PATH)
    return {
        "rows": spec["rows"],
        "cols": spec["cols"],
        "winner": winner,
        "moves": len(history),
        "final_board": _snapshot_board(state),
        "frames": frames,
    }


def _snapshot_isolation_board(st: IsolationFullState) -> list[int]:
    """Encode 9x9 IsolationFullState cells: 0=empty, 1=A, -1=B, 2=obstacle, 3=trail, 4=bomb."""
    cells = [0] * 81
    for i in range(81):
        bit = 1 << i
        if st.obstacles & bit:
            cells[i] = 2
        elif st.trails & bit:
            cells[i] = 3
    if st.bomb_pickup_active:
        cells[CENTER_CELL] = 4
    if st.placed_bomb_cell >= 0:
        cells[st.placed_bomb_cell] = 4
    cells[st.pos_a] = 1
    cells[st.pos_b] = -1
    return cells


def _iso_opponent_move(opp_kind: str, obs: Any, legal: list[Any], rng: Any) -> Any:
    if opp_kind == "random":
        return rng.choice(legal)
    passable = ALL_CELLS_MASK & ~(obs.obstacles | obs.visible_trails | (1 << obs.my_pos))
    if opp_kind in ("elite8", "mcts"):
        opp = obs.opp_pos if obs.opp_pos is not None else obs.opp_start_pos
        best, best_sc = legal[0], -1e18
        for act in legal:
            if act[0] != "move":
                continue
            mv, ov, ma, _ = voronoi_territory(1 << act[1], 1 << opp, passable | (1 << opp))
            sc = 10.0 * (mv - ov) + 4.0 * ma + 3.0 * (NEIGHBOR_MASKS[act[1]] & passable).bit_count()
            if sc > best_sc:
                best_sc, best = sc, act
        return best
    if opp_kind == "sparring":
        if obs.i_have_bomb and obs.opp_pos is not None and chebyshev_dist(obs.my_pos, obs.opp_pos) <= 2:
            if ("bomb", 2) in legal:
                return ("bomb", 2)
        if obs.bomb_pickup_pos == CENTER_CELL:
            moves = [a for a in legal if a[0] == "move"]
            if moves:
                return min(moves, key=lambda a: chebyshev_dist(a[1], CENTER_CELL))
    moves = [a for a in legal if a[0] == "move"]
    if not moves:
        return legal[0]
    rng.shuffle(moves)
    return max(moves, key=lambda a: (NEIGHBOR_MASKS[a[1]] & passable).bit_count())


def _count_blocked_mistakes() -> int:
    return sum(
        1
        for actions in SHARED_MEMORY._table.values()
        for s in actions.values()
        if s.wins == 0 and s.draws == 0 and (s.losses >= 2 or s.penalty >= 15.0)
    )


def _run_isolation_competition(
    opp_kind: str, rounds: int, games_per_round: int, time_limit: float
) -> dict[str, Any]:
    import random as _random

    opp_labels = {
        "champion": "SelfPlay-Master",
        "elite8": "Voronoi-1Ply",
        "sparring": "Bomb-Rusher",
        "mcts": "Voronoi-1Ply",
        "greedy": "Greedy-Mob",
        "random": "Random-Bot",
    }
    opp_label = opp_labels.get(opp_kind, opp_kind)
    champ = IsolationMasterAgent(name="IsolationMaster", max_depth=4, memory=SHARED_MEMORY)
    opp_self = IsolationMasterAgent(name="SelfPlay-Master", max_depth=2) if opp_kind == "champion" else None

    round_logs = []
    last_frames: list[dict[str, Any]] = []
    last_winner = 0
    last_moves = 0
    last_final_board = [0] * 81

    for r in range(1, rounds + 1):
        wins = draws = losses = 0
        total_ms = 0.0
        max_ms = 0.0
        move_cnt = 0

        for g in range(games_per_round):
            seed = 7000 + r * 100 + g
            rng = _random.Random(seed)
            st = IsolationFullState.new_random(seed=seed)
            champ.reset()
            if opp_self is not None:
                opp_self.reset()
            mp = 1 if g % 2 == 0 else -1
            frames = [{"board": _snapshot_isolation_board(st), "player": mp, "move": None, "ms": 0.0}]
            turns = 0

            while st.winner is None and turns < 160:
                obs_m = st.to_observation(mp)
                legal_m = st.legal_actions(mp)
                t0 = time.perf_counter()
                act_m = champ.choose_action_from_obs(obs_m, valid_actions=legal_m, time_limit=time_limit)
                ms = (time.perf_counter() - t0) * 1000.0
                total_ms += ms
                max_ms = max(max_ms, ms)
                move_cnt += 1

                obs_o = st.to_observation(-mp)
                legal_o = st.legal_actions(-mp)
                if opp_self is not None:
                    act_o = opp_self.choose_action_from_obs(obs_o, valid_actions=legal_o, time_limit=time_limit)
                else:
                    act_o = _iso_opponent_move(opp_kind, obs_o, legal_o, rng)

                if mp == 1:
                    st.step(act_m, act_o)
                else:
                    st.step(act_o, act_m)
                turns += 1
                frames.append({"board": _snapshot_isolation_board(st), "player": mp, "move": str(act_m), "ms": round(ms, 2)})

            champ.on_game_end([], st.winner, mp)
            if st.winner == mp:
                wins += 1
            elif st.winner == -mp:
                losses += 1
            else:
                draws += 1
            last_frames = frames
            last_winner = 1 if st.winner == mp else (-1 if st.winner == -mp else 0)
            last_moves = turns
            last_final_board = _snapshot_isolation_board(st)

        SHARED_MEMORY.prune_memory(50_000)
        SHARED_MEMORY.save(MEMORY_PATH)
        mistake_count = _count_blocked_mistakes()
        avg_ms = total_ms / max(1, move_cnt)
        round_logs.append(
            {
                "round": r,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "win_rate": round(wins / max(1, games_per_round) * 100.0, 1),
                "avg_ms": round(avg_ms, 2),
                "max_ms": round(max_ms, 2),
                "learned_states": len(SHARED_MEMORY),
                "blocked_mistakes": mistake_count,
            }
        )
        ra = ELO_RATINGS.get("IsolationMaster", 1200.0)
        rb = ELO_RATINGS.get(opp_label, 1200.0)
        for _ in range(wins):
            ra, rb = _update_elo(ra, rb, 1.0)
        for _ in range(draws):
            ra, rb = _update_elo(ra, rb, 0.5)
        for _ in range(losses):
            ra, rb = _update_elo(ra, rb, 0.0)
        ELO_RATINGS["IsolationMaster"] = round(ra, 1)
        ELO_RATINGS[opp_label] = round(rb, 1)
        MATCH_HISTORY.append(
            {
                "game": "isolation9",
                "round": r,
                "champion": "IsolationMaster",
                "opponent": opp_label,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "avg_ms": round(avg_ms, 2),
                "max_ms": round(max_ms, 2),
                "champion_elo": ELO_RATINGS["IsolationMaster"],
                "opponent_elo": ELO_RATINGS[opp_label],
            }
        )

    return {
        "game": "isolation9",
        "game_label": GAME_SPECS["isolation9"]["label"],
        "opponent": opp_label,
        "rounds": round_logs,
        "sample": {
            "rows": 9,
            "cols": 9,
            "winner": last_winner,
            "moves": last_moves,
            "final_board": last_final_board,
            "frames": last_frames,
        },
    }


def run_competition(game_key: str, opp_kind: str, rounds: int, games_per_round: int, time_limit: float) -> dict[str, Any]:
    if game_key == "isolation9":
        return _run_isolation_competition(opp_kind, rounds, games_per_round, time_limit)
    spec = GAME_SPECS[game_key]
    champ = make_agent("champion", SHARED_MEMORY)
    opp = make_agent(opp_kind, SHARED_MEMORY)

    round_logs = []
    for r in range(1, rounds + 1):
        st = run_arena(
            spec["factory"],
            champ,
            opp,
            num_games=games_per_round,
            time_limit=time_limit,
            learn=True,
        )
        SHARED_MEMORY.prune_memory(50_000)
        SHARED_MEMORY.save(MEMORY_PATH)
        mistake_count = sum(
            1
            for actions in SHARED_MEMORY._table.values()
            for s in actions.values()
            if s.wins == 0 and s.draws == 0 and (s.losses >= 3 or (s.losses >= 2 and s.penalty >= 35.0))
        )
        round_logs.append(
            {
                "round": r,
                "wins": st.p1_wins,
                "draws": st.draws,
                "losses": st.p2_wins,
                "win_rate": round(st.p1_win_rate * 100.0, 1),
                "avg_ms": round(st.p1_avg_ms, 2),
                "max_ms": round(st.p1_max_ms, 2),
                "learned_states": len(SHARED_MEMORY),
                "blocked_mistakes": mistake_count,
            }
        )
        ra = ELO_RATINGS.get(champ.name, 1200.0)
        rb = ELO_RATINGS.get(opp.name, 1200.0)
        for _ in range(st.p1_wins):
            ra, rb = _update_elo(ra, rb, 1.0)
        for _ in range(st.draws):
            ra, rb = _update_elo(ra, rb, 0.5)
        for _ in range(st.p2_wins):
            ra, rb = _update_elo(ra, rb, 0.0)
        ELO_RATINGS[champ.name] = round(ra, 1)
        ELO_RATINGS[opp.name] = round(rb, 1)
        MATCH_HISTORY.append(
            {
                "game": game_key,
                "round": r,
                "champion": champ.name,
                "opponent": opp.name,
                "wins": st.p1_wins,
                "draws": st.draws,
                "losses": st.p2_wins,
                "avg_ms": round(st.p1_avg_ms, 2),
                "max_ms": round(st.p1_max_ms, 2),
                "champion_elo": ELO_RATINGS[champ.name],
                "opponent_elo": ELO_RATINGS[opp.name],
            }
        )

    sample = play_visual_sample(game_key, opp_kind, time_limit)
    return {
        "game": game_key,
        "game_label": spec["label"],
        "opponent": opp.name,
        "rounds": round_logs,
        "sample": sample,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>AgentWars 2026 — Live Browser Competition Arena</title>
  <style>
    :root { --bg:#0b1020; --card:#131b31; --border:#253252; --text:#eef2ff; --muted:#94a3b8; --accent:#38bdf8; --green:#22c55e; --red:#ef4444; --amber:#f59e0b; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin:0; background:var(--bg); color:var(--text); padding:24px; }
    .wrap { max-width:1100px; margin:0 auto; display:grid; gap:18px; }
    .header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    h1 { margin:0; font-size:22px; }
    .badge { background:#1e293b; border:1px solid var(--border); padding:6px 12px; border-radius:999px; font-size:13px; color:var(--accent); }
    .controls { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; display:flex; flex-wrap:wrap; gap:12px; align-items:end; }
    label { display:flex; flex-direction:column; gap:6px; font-size:12px; color:var(--muted); }
    select, input, button { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:14px; }
    button { background:var(--accent); color:#04121f; font-weight:700; cursor:pointer; border:none; }
    button:disabled { opacity:.6; cursor:wait; }
    .grid { display:grid; grid-template-columns: 1.15fr 0.85fr; gap:18px; }
    @media (max-width: 820px) { .grid { grid-template-columns:1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
    th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    .board { display:grid; gap:6px; margin-top:12px; justify-content:center; }
    .cell { width:44px; height:44px; border-radius:8px; background:#0f172a; border:1px solid var(--border); display:flex; align-items:center; justify-content:center; font-weight:800; font-size:18px; }
    .p1 { color:var(--accent); background:#0c2742; border-color:var(--accent); }
    .p2 { color:var(--amber); background:#33220c; border-color:var(--amber); }
    .obs { background:#334155; color:#94a3b8; border-color:#475569; }
    .trail { background:#1e293b; color:#475569; font-size:12px; }
    .bomb { background:#450a0a; color:#f87171; border-color:#ef4444; }
    .status { font-size:13px; color:var(--muted); margin-top:8px; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>AgentWars 2026 — Browser Competition Arena</h1>
    <span class="badge" id="memBadge">Memory: loading...</span>
  </div>

  <div class="controls">
    <label>Game
      <select id="game">
        <option value="isolation9" selected>Isolation Arena (9x9 Fog + Bomb)</option>
        <option value="live5">Grid 5x5 (k=4)</option>
        <option value="gomoku9">Gomoku 9x9 (k=5)</option>
        <option value="connect4">Connect-4 (6x7)</option>
        <option value="connect7">Connect-7 (7x9, k=5)</option>
        <option value="othello">Othello (6x6)</option>
        <option value="breakthrough">Breakthrough (6x6 Chess-Lite)</option>
        <option value="dotsboxes">Dots &amp; Boxes (3x3)</option>
        <option value="mancala">Mancala (6 pits)</option>
        <option value="nim">Nim Heaps (3,5,7)</option>
        <option value="live3">Grid 3x3 (k=3)</option>
      </select>
    </label>
    <label>Opponent Bot
      <select id="opponent">
        <option value="elite8">Voronoi-1Ply / EliteAB-8</option>
        <option value="sparring">Bomb-Rusher / SparringAB-6</option>
        <option value="mcts">Voronoi-1Ply / MCTS-Bot</option>
        <option value="greedy">Greedy-Mob / Greedy-Bot</option>
        <option value="random">Random-Bot</option>
        <option value="champion">SelfPlay-Master</option>
      </select>
    </label>
    <label>Rounds
      <input id="rounds" type="number" min="1" max="10" value="3" style="width:72px" />
    </label>
    <label>Games/Round
      <input id="games" type="number" min="2" max="20" value="4" style="width:88px" />
    </label>
    <label>Budget (s)
      <input id="budget" type="number" step="0.05" min="0.05" max="3.5" value="0.12" style="width:82px" />
    </label>
    <label>Remote access token (remote mode only)
      <input id="arenaToken" type="password" autocomplete="off" placeholder="Optional on localhost" />
    </label>
    <button id="runBtn" onclick="runCompetition()">Run Competition</button>
  </div>

  <div class="grid">
    <div class="card">
      <h3 style="margin:0 0 6px">Round-by-Round Performance & Mistake Learning</h3>
      <div class="status" id="runStatus">Choose a game and click Run Competition.</div>
      <table>
        <thead>
          <tr><th>Round</th><th>W-D-L</th><th>Win%</th><th>Avg ms</th><th>Max ms</th><th>States</th><th>Blocked Mistakes</th></tr>
        </thead>
        <tbody id="resultsBody"></tbody>
      </table>
    </div>
    <div class="card">
      <h3 style="margin:0 0 6px">Sample Match Final Board</h3>
      <div class="status" id="boardInfo">No match run yet.</div>
      <div class="board" id="board"></div>
    </div>
  </div>
</div>

<script>
async function refreshStatus() {
  const token = document.getElementById('arenaToken').value.trim();
  const headers = token ? {'Authorization': `Bearer ${token}`} : {};
  const r = await fetch('/api/status', {headers});
  if (!r.ok) {
    document.getElementById('memBadge').textContent = 'Enter the remote access token to view status.';
    return;
  }
  const d = await r.json();
  document.getElementById('memBadge').textContent =
    `Memory: ${d.learned_states} states | ${d.blocked_mistakes} mistakes blocked`;
}

function renderBoard(sample) {
  const el = document.getElementById('board');
  const cellSize = sample.cols >= 9 ? 36 : 44;
  el.style.gridTemplateColumns = `repeat(${sample.cols}, ${cellSize}px)`;
  el.innerHTML = '';
  const isIso = sample.cols === 9 && sample.final_board.some(v => v >= 2);
  for (const v of sample.final_board) {
    const c = document.createElement('div');
    let cls = 'cell';
    let txt = '';
    if (v === 1) { cls += ' p1'; txt = isIso ? 'A' : 'X'; }
    else if (v === -1) { cls += ' p2'; txt = isIso ? 'B' : 'O'; }
    else if (v === 2) { cls += ' obs'; txt = '#'; }
    else if (v === 3) { cls += ' trail'; txt = '·'; }
    else if (v === 4) { cls += ' bomb'; txt = 'B*'; }
    c.className = cls;
    c.style.width = cellSize + 'px';
    c.style.height = cellSize + 'px';
    c.textContent = txt;
    el.appendChild(c);
  }
  const w = sample.winner === 1 ? 'Our Agent Won' : sample.winner === -1 ? 'Opponent Won' : 'Draw';
  document.getElementById('boardInfo').textContent = `${w} in ${sample.moves} moves`;
}

async function runCompetition() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  document.getElementById('runStatus').textContent = 'Running multi-round competition...';
  try {
    const payload = {
      game: document.getElementById('game').value,
      opponent: document.getElementById('opponent').value,
      rounds: Number(document.getElementById('rounds').value),
      games: Number(document.getElementById('games').value),
      time_limit: Number(document.getElementById('budget').value),
    };
    const token = document.getElementById('arenaToken').value.trim();
    const headers = {'Content-Type': 'application/json'};
    if (token) headers.Authorization = `Bearer ${token}`;
    const res = await fetch('/api/compete', {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      document.getElementById('runStatus').textContent = data.error || 'Competition request failed.';
      return;
    }
    const tbody = document.getElementById('resultsBody');
    tbody.innerHTML = '';
    for (const row of data.rounds) {
      const tr = document.createElement('tr');
      for (const value of [
        `#${row.round}`, `${row.wins}-${row.draws}-${row.losses}`,
        `${row.win_rate}%`, row.avg_ms, row.max_ms,
        row.learned_states, row.blocked_mistakes
      ]) {
        const td = document.createElement('td');
        td.textContent = String(value);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    document.getElementById('runStatus').textContent =
      `Completed ${data.game_label} vs ${data.opponent} (${data.rounds.length} rounds).`;
    renderBoard(data.sample);
    await refreshStatus();
  } finally {
    btn.disabled = false;
  }
}

refreshStatus();
</script>
</body>
</html>
"""


class ArenaHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if not _request_host_allowed(
            self.headers.get("Host", ""), getattr(self.server, "allow_remote", False)
        ):
            self._send_json({"error": "invalid host"}, status=403)
            return
        if self.path.startswith("/api/") and not _request_is_authorized(
            self.headers.get("Authorization", ""),
            getattr(self.server, "allow_remote", False),
            getattr(self.server, "remote_token", ""),
        ):
            self._send_json({"error": "authentication required"}, status=401)
            return
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/status":
            mistake_count = _count_blocked_mistakes()
            self._send_json(
                {
                    "learned_states": len(SHARED_MEMORY),
                    "blocked_mistakes": mistake_count,
                }
            )
        elif self.path == "/api/elo":
            standings = sorted(
                [{"name": k, "elo": round(v, 1)} for k, v in ELO_RATINGS.items()],
                key=lambda x: x["elo"],
                reverse=True,
            )
            self._send_json(
                {
                    "elo": {k: round(v, 1) for k, v in ELO_RATINGS.items()},
                    "standings": standings,
                    "matches": MATCH_HISTORY[-50:],
                    "total_matches": len(MATCH_HISTORY),
                }
            )
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        if self.path != "/api/compete":
            self._send_json({"error": "not found"}, status=404)
            return

        # Reject DNS-rebinding and cross-site browser requests. Requests from
        # command-line clients may omit Origin; browser requests may not spoof
        # a different origin than the Host they reached.
        host = self.headers.get("Host", "")
        host_authority = _parse_http_authority(host)
        allow_remote = getattr(self.server, "allow_remote", False)
        if host_authority is None or not _request_host_allowed(host, allow_remote):
            self._send_json({"error": "invalid host"}, status=403)
            return
        if not _request_is_authorized(
            self.headers.get("Authorization", ""),
            allow_remote,
            getattr(self.server, "remote_token", ""),
        ):
            self._send_json({"error": "authentication required"}, status=401)
            return
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed_origin = urlsplit(origin)
            except ValueError:
                self._send_json({"error": "invalid origin"}, status=403)
                return
            origin_authority = _parse_http_authority(parsed_origin.netloc)
            if parsed_origin.scheme != "http" or origin_authority != host_authority:
                self._send_json({"error": "cross-origin request rejected"}, status=403)
                return

        if self.headers.get_content_type() != "application/json":
            self._send_json({"error": "content type must be application/json"}, status=415)
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except (TypeError, ValueError):
            length = -1
        if length < 0 or length > _MAX_REQUEST_BYTES:
            self._send_json({"error": "invalid request size"}, status=413 if length > _MAX_REQUEST_BYTES else 400)
            return

        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("request must be a JSON object")
            game = body.get("game", "live5")
            opponent = body.get("opponent", "sparring")
            rounds = body.get("rounds", 3)
            games = body.get("games", 4)
            time_limit = body.get("time_limit", 0.12)
            if game not in GAME_SPECS:
                raise ValueError("unknown game")
            if opponent not in {"champion", "elite8", "sparring", "mcts", "greedy", "random"}:
                raise ValueError("unknown opponent")
            if type(rounds) is not int or not 1 <= rounds <= 10:
                raise ValueError("rounds must be an integer from 1 to 10")
            if type(games) is not int or not 2 <= games <= 20:
                raise ValueError("games must be an integer from 2 to 20")
            if isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)):
                raise ValueError("time_limit must be numeric")
            time_limit = float(time_limit)
            if not math.isfinite(time_limit) or not 0.05 <= time_limit <= 3.5:
                raise ValueError("time_limit must be between 0.05 and 3.5 seconds")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        if not _COMPETITION_LOCK.acquire(blocking=False):
            self._send_json({"error": "a competition is already running"}, status=409)
            return
        try:
            result = run_competition(game, opponent, rounds, games, time_limit)
        except Exception:
            # Do not expose internal exception details or filesystem paths.
            self._send_json({"error": "competition failed"}, status=500)
            return
        finally:
            _COMPETITION_LOCK.release()
        self._send_json(result)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AgentWars browser competition server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow non-loopback binding; requires AGENTWARS_ARENA_TOKEN (at least 32 characters)",
    )
    args = parser.parse_args()
    try:
        is_loopback = args.host.lower() == "localhost" or ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback and not args.allow_remote:
        parser.error("non-loopback --host requires explicit --allow-remote")
    remote_token = os.environ.get("AGENTWARS_ARENA_TOKEN", "")
    if args.allow_remote and len(remote_token) < 32:
        parser.error("--allow-remote requires AGENTWARS_ARENA_TOKEN with at least 32 characters")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    class _StrictServer(ThreadingHTTPServer):
        allow_reuse_address = False

    server = _StrictServer((args.host, args.port), ArenaHandler)
    server.allow_remote = args.allow_remote
    server.remote_token = remote_token if args.allow_remote else ""
    print(f"AgentWars Browser Arena listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
