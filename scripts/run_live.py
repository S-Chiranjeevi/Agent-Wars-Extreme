"""Live AgentWars 2026 competition runner & SDK integration entry point.

Reads credentials strictly from environment variables or a gitignored `.env`
file (never hardcoded). Supports:
- Simultaneous multi-match routing by `match_id`
- Isolation Arena default game mode (`--game isolation`) & `--isolation-mock`
- Resilient reconnect & heartbeat transport for the official AgentWars SDK / REST API
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

# Ensure repo root is importable when invoked as `python scripts/run_live.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.core.baselines import GreedyHeuristicAgent
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.connect_k import ConnectKState
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    NEIGHBOR_MASKS,
    IsolationFullState,
    decode_isolation_action,
    parse_isolation_raw_state,
)
from agentwars.games.live_game import LiveGameState
from agentwars.sdk_adapter import CompetitionRunner

TRAINED_BOOK_PATH = REPO_ROOT / "agentwars" / "data" / "trained_book.json"


def load_env_file(env_path: Optional[Path] = None) -> dict[str, str]:
    """Load key=value pairs from `.env` into os.environ without overwriting set vars."""
    path = env_path or (REPO_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def configure_logging(log_file: Optional[Path] = None) -> logging.Logger:
    """Configure console + file structured logging for live match diagnostics."""
    log_target = log_file or (REPO_ROOT / "logs" / "live_agent.log")
    log_target.parent.mkdir(parents=True, exist_ok=True)

    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_target, encoding="utf-8"),
        ],
        force=True,
    )
    return logging.getLogger("agentwars.live")


def get_required_config() -> tuple[str, str, float]:
    """Read token, server URL, and turn time budget from environment."""
    load_env_file()
    token = (
        os.environ.get("AGENTWARS_API_TOKEN", "").strip()
        or os.environ.get("TEAM_TOKEN", "").strip()
    )
    server_url = (
        os.environ.get("AGENTWARS_SERVER_URL", "").strip()
        or os.environ.get("SERVER_URL", "").strip()
    )
    try:
        time_limit = float(os.environ.get("AGENTWARS_TIME_LIMIT", "3.4"))
    except ValueError as exc:
        raise RuntimeError("AGENTWARS_TIME_LIMIT must be a number between 0.05 and 4.5") from exc

    if not token or token == "your_team_api_token_here":
        raise RuntimeError(
            "AGENTWARS_API_TOKEN / TEAM_TOKEN is not set. Put it in a gitignored `.env` file "
            "or export it in your shell."
        )
    if not math.isfinite(time_limit) or not 0.05 <= time_limit <= 4.5:
        raise RuntimeError("AGENTWARS_TIME_LIMIT must be a finite number between 0.05 and 4.5")
    return token, server_url, time_limit


def default_parse_state(raw_state: Any) -> ConnectKState:
    """Placeholder parser until `agentwars.games.live_game.parse_raw_state` is used."""
    try:
        from agentwars.games.live_game import parse_raw_state  # type: ignore

        return parse_raw_state(raw_state)
    except ImportError:
        return ConnectKState(
            rows=raw_state.get("rows", 6),
            cols=raw_state.get("cols", 7),
            win_k=raw_state.get("win_k", 4),
            board=tuple(raw_state["board"]),
            heights=tuple(raw_state["heights"]),
            player=raw_state.get("player", 1),
        )


def build_runner(
    time_limit: float = 3.4,
    memory_path: Optional[str] = None,
    book_path: Optional[str | Path] = None,
    match_log_dir: Optional[str | Path] = None,
) -> CompetitionRunner:
    """Construct the competition runner backed by ExperienceMemory + HybridPortfolioAgent."""
    mem_file = memory_path or str(REPO_ROOT / "data" / "live_memory.json")
    curated_book = Path(book_path) if book_path is not None else TRAINED_BOOK_PATH
    log_dir = match_log_dir if match_log_dir is not None else (REPO_ROOT / "data" / "match_logs")

    memory = ExperienceMemory(mem_file)
    if not os.path.exists(mem_file) and curated_book.exists():
        memory.load(str(curated_book))
        logging.getLogger("agentwars.live").info(
            "Loaded curated opening book | path=%s | entries=%d",
            curated_book,
            len(memory),
        )
    agent = HybridPortfolioAgent(name="LiveHybridChampion", max_depth=12, memory=memory)
    return CompetitionRunner(
        parser=default_parse_state,
        agent=agent,
        memory_path=mem_file,
        time_limit=time_limit,
        match_log_dir=log_dir,
        agent_factory=lambda: HybridPortfolioAgent(
            name="LiveHybridChampion", max_depth=12, memory=memory
        ),
    )


ISOLATION_BOOK_PATH = REPO_ROOT / "agentwars" / "data" / "isolation_book.json"


def build_isolation_runner(
    time_limit: float = 3.4,
    memory_path: Optional[str] = None,
    match_log_dir: Optional[str | Path] = None,
) -> CompetitionRunner:
    """Construct the multi-match competition runner for AgentWars 2026 Isolation Arena."""
    mem_file = memory_path or str(REPO_ROOT / "data" / "live_memory.json")
    log_dir = match_log_dir if match_log_dir is not None else (REPO_ROOT / "data" / "match_logs")
    memory = ExperienceMemory(mem_file)
    if not os.path.exists(mem_file) and ISOLATION_BOOK_PATH.exists():
        memory.load(str(ISOLATION_BOOK_PATH))
    return CompetitionRunner(
        parser=parse_isolation_raw_state,
        agent=IsolationMasterAgent(name="IsolationMaster", memory=memory),
        memory_path=mem_file,
        time_limit=time_limit,
        match_log_dir=log_dir,
        agent_factory=lambda: IsolationMasterAgent(name="IsolationMaster", memory=memory),
    )


def run_dry_run(time_limit: float = 0.25, game: str = "live") -> Any:
    """Smoke-test the full match lifecycle locally without needing the live server."""
    log = configure_logging()
    if game == "isolation":
        runner = build_isolation_runner(time_limit=time_limit)
        try:
            runner.reset_match(my_player=1, match_id="dry-run-iso")
            sample_state = {
                "match_id": "dry-run-iso",
                "turn": 1,
                "my_player": 1,
                "my_pos": [4, 3],
                "opp_pos": [4, 5],
                "obstacles": [[1, 1], [1, 7]],
                "trails": [],
                "bomb": {"pickup_active": False, "owner": 0},
            }
            valid = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
            move = runner.play(sample_state, valid, match_id="dry-run-iso")
            runner.finish_match(winner=1, match_id="dry-run-iso")
            log.info("Isolation dry-run succeeded | chosen_move=%r", move)
            return move
        finally:
            runner.close()

    runner = build_runner(time_limit=time_limit)
    try:
        runner.reset_match(my_player=1)
        sample_state = {"rows": 3, "cols": 3, "win_k": 3, "board": [0] * 9, "player": 1}
        valid = [0, 1, 2, 3, 4, 5, 6]
        move = runner.play(sample_state, valid)
        runner.finish_match(winner=1)
        log.info("Dry-run succeeded | chosen_move=%r", move)
        return move
    finally:
        runner.close()


def run_mock_server(
    time_limit: float = 0.25,
    memory_path: Optional[str] = None,
    match_log_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Multi-turn local mock-server smoke test against GreedyHeuristicAgent."""
    log = configure_logging()
    runner = build_runner(
        time_limit=time_limit,
        memory_path=memory_path,
        match_log_dir=match_log_dir,
    )
    opp = GreedyHeuristicAgent(name="MockServerOpponent")
    state = LiveGameState(rows=5, cols=5, win_k=4)
    turns = 0
    try:
        runner.reset_match(my_player=1)
        while not state.is_terminal():
            if state.current_player() == 1:
                raw_state = {
                    "rows": state.rows,
                    "cols": state.cols,
                    "win_k": state.win_k,
                    "board": list(state.board),
                    "player": 1,
                    "moves_played": state.moves_played,
                    "last_move": state.last_move,
                    "consecutive_passes": state.consecutive_passes,
                }
                action = runner.play(raw_state, valid_actions=state.legal_actions())
            else:
                action = opp.choose_action(state, time_limit=time_limit)
            state = state.apply_action(action)
            turns += 1

        winner = state.winner()
        runner.finish_match(winner=winner)
        log.info(
            "Mock-server match complete | winner=%s | turns=%d | log=%s",
            winner,
            turns,
            runner.last_match_log_path,
        )
        return {
            "winner": winner,
            "turns": turns,
            "match_log": str(runner.last_match_log_path)
            if runner.last_match_log_path is not None
            else None,
        }
    finally:
        runner.close()


def run_isolation_mock(
    time_limit: float = 0.25,
    memory_path: Optional[str] = None,
    match_log_dir: Optional[str | Path] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a full 9x9 Isolation Arena fog-of-war match end-to-end and verify JSONL logs."""
    log = configure_logging()
    runner = build_isolation_runner(
        time_limit=time_limit,
        memory_path=memory_path,
        match_log_dir=match_log_dir,
    )
    state = IsolationFullState.new_random(seed=seed)
    match_id = f"isolation-mock-{seed}"
    rng = random.Random(seed ^ 0xBEEF)
    turns = 0
    try:
        runner.reset_match(my_player=1, match_id=match_id)
        while state.winner is None and turns < 200:
            obs_p1 = state.to_observation(1)
            legal_p1 = state.legal_actions(1)
            # Present external mixed formats (e.g. (r, c) tuples & {"action": "bomb", ...})
            ext_valid = [
                (divmod(act[1], 9) if act[0] == "move" else {"action": "bomb", "countdown": act[1]})
                for act in legal_p1
            ]
            chosen_ext = runner.play(obs_p1, valid_actions=ext_valid, match_id=match_id)
            assert chosen_ext in ext_valid, f"Returned illegal action {chosen_ext!r}"
            act_p1 = decode_isolation_action(chosen_ext, obs_p1.my_pos)

            # Simple greedy-mobility opponent under fog of war
            obs_p2 = state.to_observation(-1)
            legal_p2 = state.legal_actions(-1)
            passable_p2 = ALL_CELLS_MASK & ~(obs_p2.obstacles | obs_p2.visible_trails)
            move_p2 = [a for a in legal_p2 if a[0] == "move"]
            if move_p2:
                rng.shuffle(move_p2)
                act_p2 = max(move_p2, key=lambda a: (NEIGHBOR_MASKS[a[1]] & passable_p2).bit_count())
            else:
                act_p2 = legal_p2[0]

            state.step(act_p1, act_p2)
            turns += 1

        log_path = runner.finish_match(winner=state.winner, match_id=match_id)
        log.info(
            "Isolation mock match complete | seed=%d | winner=%s | turns=%d | log=%s",
            seed,
            state.winner,
            turns,
            log_path,
        )
        return {
            "seed": seed,
            "winner": state.winner,
            "turns": turns,
            "match_log": str(log_path) if log_path is not None else None,
        }
    finally:
        runner.close()


def _http_json_request(
    url: str,
    token: str,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Perform an authenticated JSON HTTP request without logging credentials."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "X-API-Token": token,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _detect_official_sdk() -> Optional[Any]:
    """Attempt to import an installed official AgentWars SDK package if present."""
    for mod_name in ("agentwars_sdk", "agentwars_client", "agentwars_official"):
        try:
            return importlib.import_module(mod_name)
        except ImportError:
            continue
    return None


def _run_http_polling_loop(
    runner: CompetitionRunner,
    token: str,
    server_url: str,
    log: logging.Logger,
    max_reconnects: Optional[int] = None,
) -> None:
    """Resilient HTTP polling transport with exponential backoff and heartbeat logs."""
    base = server_url.rstrip("/")
    poll_path = os.environ.get("AGENTWARS_POLL_PATH", "/api/agent/next")
    move_path = os.environ.get("AGENTWARS_MOVE_PATH", "/api/agent/action")
    poll_url = f"{base}{poll_path}"
    move_url = f"{base}{move_path}"

    backoff = 0.5
    reconnect_count = 0
    last_heartbeat = 0.0

    while True:
        now = time.monotonic()
        if now - last_heartbeat >= 15.0:
            log.info(
                "Live transport heartbeat | active_matches=%s | backoff=%.1fs",
                runner.active_match_ids(),
                backoff,
            )
            last_heartbeat = now

        try:
            event = _http_json_request(poll_url, token=token, method="GET", timeout=10.0)
            backoff = 0.5
            if not event:
                time.sleep(0.1)
                continue

            evt_type = str(event.get("event", event.get("type", "turn"))).lower()
            match_id = str(event.get("match_id", event.get("game_id", "default")))

            if evt_type in ("match_start", "start"):
                my_player = int(event.get("player", event.get("my_player", 1)))
                runner.reset_match(my_player=my_player, match_id=match_id)
            elif evt_type in ("match_end", "end", "finished"):
                runner.finish_match(winner=event.get("winner"), match_id=match_id)
            elif evt_type in ("turn", "move", "decision") or "valid_actions" in event:
                raw_state = event.get("state", event)
                valid_actions = list(event.get("valid_actions", []))
                if valid_actions:
                    chosen = runner.play(raw_state, valid_actions, match_id=match_id)
                    _http_json_request(
                        move_url,
                        token=token,
                        method="POST",
                        payload={
                            "match_id": match_id,
                            "action": chosen,
                            "turn": event.get("turn"),
                        },
                        timeout=4.0,
                    )
            else:
                time.sleep(0.1)
        except urllib.error.HTTPError as exc:
            if exc.code == 204:
                backoff = 0.5
                time.sleep(0.15)
                continue
            reconnect_count += 1
            log.warning("HTTP transport error (%d); retrying in %.1fs", exc.code, backoff)
            if max_reconnects is not None and reconnect_count >= max_reconnects:
                raise
            time.sleep(backoff)
            backoff = min(15.0, backoff * 2.0)
        except Exception as exc:
            reconnect_count += 1
            log.warning("Transport error (%s); retrying in %.1fs", exc, backoff)
            if max_reconnects is not None and reconnect_count >= max_reconnects:
                raise
            time.sleep(backoff)
            backoff = min(15.0, backoff * 2.0)


def run_live(game: str = "isolation") -> None:
    """Connect to the official AgentWars SDK or REST transport and play live matches."""
    log = configure_logging()
    token, server_url, time_limit = get_required_config()
    runner = (
        build_isolation_runner(time_limit=time_limit)
        if game == "isolation"
        else build_runner(time_limit=time_limit)
    )
    log.info(
        "Live runner initialized | game=%s | server_url_configured=%s | time_limit=%.2fs",
        game,
        bool(server_url),
        time_limit,
    )

    try:
        sdk_mod = _detect_official_sdk()
        if sdk_mod is not None and hasattr(sdk_mod, "AgentWarsClient"):
            backoff = 0.5
            while True:
                try:
                    client = sdk_mod.AgentWarsClient(token=token, server_url=server_url)
                    client.on_match_start(
                        lambda info: runner.reset_match(
                            my_player=info.get("player", 1),
                            match_id=info.get("match_id"),
                        )
                    )
                    client.on_turn(
                        lambda state, valid_actions, match_id=None: runner.play(
                            state, valid_actions, match_id=match_id
                        )
                    )
                    client.on_match_end(
                        lambda result: runner.finish_match(
                            winner=result.get("winner"),
                            match_id=result.get("match_id"),
                        )
                    )
                    backoff = 0.5
                    client.run()
                except KeyboardInterrupt:
                    log.info("Live runner interrupted by user; shutting down.")
                    break
                except Exception as exc:
                    log.warning("Official SDK loop error (%s); reconnecting in %.1fs", exc, backoff)
                    time.sleep(backoff)
                    backoff = min(15.0, backoff * 2.0)
            return

        if server_url.startswith(("ws://", "wss://")) and game == "isolation":
            import play as official_play
            from client import AgentConfig, run_agent

            mode_raw = os.environ.get("MODE", "tournament").strip().lower()
            mode = "practice" if mode_raw == "practice" else "tournament"
            viewer_port = int(os.environ.get("VIEWER_PORT", "3000"))
            cfg = AgentConfig(
                server_url=server_url,
                mode=mode,  # type: ignore[arg-type]
                team_name=os.environ.get("TEAM_NAME", "AgentWarsExtreme"),
                team_token=token,
                viewer_port=viewer_port,
            )
            log.info("Launching official AgentWars-py WebSocket client | mode=%s", mode)
            run_agent(
                official_play.setup_match,
                official_play.on_turn,
                official_play.on_match_end,
                official_play.tournament_state,
                config=cfg,
            )
            return

        if server_url.startswith(("http://", "https://")):
            _run_http_polling_loop(runner, token=token, server_url=server_url, log=log)
            return

        raise NotImplementedError(
            "Official AgentWars WebSocket server URL not configured. Set SERVER_URL=ws://... in `.env`, "
            "run `python play.py`, or test locally with `--dry-run`, `--mock-server`, or `--isolation-mock`."
        )
    finally:
        runner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentWars 2026 live SDK runner")
    parser.add_argument(
        "--game",
        choices=("isolation", "live"),
        default="isolation",
        help="Target game mode (default: isolation)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a local match lifecycle check without connecting to the live server",
    )
    parser.add_argument(
        "--mock-server",
        action="store_true",
        help="Run a full multi-turn local mock-server match and verify JSONL logging",
    )
    parser.add_argument(
        "--isolation-mock",
        action="store_true",
        help="Run a full 9x9 Isolation Arena fog-of-war mock match and verify JSONL logging",
    )
    args = parser.parse_args()
    if args.dry_run:
        run_dry_run(game=args.game)
    elif args.mock_server:
        run_mock_server()
    elif args.isolation_mock:
        run_isolation_mock()
    else:
        run_live(game=args.game)


if __name__ == "__main__":
    main()
