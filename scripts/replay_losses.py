"""Replay lost match logs and record losing lines into ExperienceMemory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.core.memory import ExperienceMemory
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay match logs into ExperienceMemory")
    parser.add_argument("log_file", help="Path to JSON match log file")
    parser.add_argument("--memory", default="data/live_memory.json")
    args = parser.parse_args()
    count = ingest_match_log(args.log_file, args.memory)
    print(f"Ingested {count} match(es) into {args.memory}")
