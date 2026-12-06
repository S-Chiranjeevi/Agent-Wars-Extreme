"""Live AgentWars 2026 competition runner & SDK integration entry point.

Reads credentials strictly from environment variables or a gitignored `.env`
file (never hardcoded). Run `--dry-run` to validate the full runner pipeline
locally before wiring the official SDK callback.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

# Ensure repo root is importable when invoked as `python scripts/run_live.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.connect_k import ConnectKState
from agentwars.sdk_adapter import CompetitionRunner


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
    token = os.environ.get("AGENTWARS_API_TOKEN", "").strip()
    server_url = os.environ.get("AGENTWARS_SERVER_URL", "").strip()
    time_limit = float(os.environ.get("AGENTWARS_TIME_LIMIT", "3.4"))

    if not token or token == "your_team_api_token_here":
        raise RuntimeError(
            "AGENTWARS_API_TOKEN is not set. Put it in a gitignored `.env` file "
            "or export it in your shell."
        )
    return token, server_url, time_limit


def default_parse_state(raw_state: Any) -> ConnectKState:
    """Placeholder parser until Member 2 pushes `agentwars.games.live_game.parse_raw_state`."""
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
) -> CompetitionRunner:
    """Construct the competition runner backed by ExperienceMemory + AlphaBetaAgent."""
    mem_file = memory_path or str(REPO_ROOT / "data" / "live_memory.json")
    memory = ExperienceMemory(mem_file)
    agent = HybridPortfolioAgent(name="LiveHybridChampion", max_depth=12, memory=memory)
    return CompetitionRunner(
        parser=default_parse_state,
        agent=agent,
        memory_path=mem_file,
        time_limit=time_limit,
    )


def run_dry_run(time_limit: float = 0.25) -> Any:
    """Smoke-test the full match lifecycle locally without needing the live server."""
    log = configure_logging()
    runner = build_runner(time_limit=time_limit)
    try:
        runner.reset_match(my_player=1)
        sample_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
        valid = [0, 1, 2, 3, 4, 5, 6]
        move = runner.play(sample_state, valid)
        runner.finish_match(winner=1)
        log.info("Dry-run succeeded | chosen_move=%r", move)
        return move
    finally:
        runner.close()


def run_live() -> None:
    """Connect to the official AgentWars SDK and play live matches."""
    log = configure_logging()
    token, server_url, time_limit = get_required_config()
    runner = build_runner(time_limit=time_limit)
    log.info(
        "Live runner initialized | server_url=%s | time_limit=%.2fs | token_len=%d",
        server_url or "<sdk-default>",
        time_limit,
        len(token),
    )

    # TODO(member-1): Wire the official AgentWars SDK client once released at 9:00 AM:
    # Example pattern:
    #   client = AgentWarsClient(token=token, server_url=server_url)
    #   client.on_match_start(lambda info: runner.reset_match(my_player=info["player"]))
    #   client.on_turn(lambda state, valid_actions: runner.play(state, valid_actions))
    #   client.on_match_end(lambda result: runner.finish_match(winner=result["winner"]))
    #   client.run()
    runner.close()
    raise NotImplementedError(
        "Official AgentWars SDK transport not yet wired. Paste the SDK docs/package "
        "into `scripts/run_live.py` or run `python scripts/run_live.py --dry-run`."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentWars 2026 live SDK runner")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a local match lifecycle check without connecting to the live server",
    )
    args = parser.parse_args()
    if args.dry_run:
        run_dry_run()
    else:
        run_live()


if __name__ == "__main__":
    main()
