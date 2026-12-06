"""Replay lost match logs and record losing lines into ExperienceMemory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Hashable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.core.memory import ExperienceMemory, make_grid_symmetry_fn
from agentwars.games.live_game import normalize_player, parse_raw_state


def _default_replay_symmetry_fn():
    by_len = {
        9: make_grid_symmetry_fn(3, 3, action_mode="cell"),
        16: make_grid_symmetry_fn(4, 4, action_mode="cell"),
        25: make_grid_symmetry_fn(5, 5, action_mode="cell"),
        36: make_grid_symmetry_fn(6, 6, action_mode="cell"),
        42: make_grid_symmetry_fn(6, 7, action_mode="col"),
    }

    def canonicalize(state_key: Hashable, action: Any) -> tuple[Hashable, Any]:
        if isinstance(state_key, tuple) and state_key and isinstance(state_key[0], tuple):
            fn = by_len.get(len(state_key[0]))
            if fn is not None:
                return fn(state_key, action)
        return state_key, action

    return canonicalize


def _load_match_payloads(log_path: Path) -> list[dict[str, Any]]:
    text = log_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if log_path.suffix == ".jsonl" or "\n" in text:
        matches: list[dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line)
                if isinstance(obj, list):
                    matches.extend(obj)
                else:
                    matches.append(obj)
        return matches
    payload = json.loads(text)
    return payload if isinstance(payload, list) else [payload]


def ingest_match_log(
    log_path: str | Path,
    memory_path: str | Path = "data/live_memory.json",
    memory: Optional[ExperienceMemory] = None,
    max_entries: int = 5000,
) -> int:
    """Ingest a JSON/JSONL match log (`my_player`, `winner`, `turns: [{state, action, player}]`)."""
    matches = _load_match_payloads(Path(log_path))
    if not matches:
        return 0

    mem = memory if memory is not None else ExperienceMemory(
        str(memory_path), symmetry_fn=_default_replay_symmetry_fn()
    )
    if mem.symmetry_fn is None:
        mem.symmetry_fn = _default_replay_symmetry_fn()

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

    mem.prune_memory(max_entries=max_entries)
    mem.save(str(memory_path))
    return ingested


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay match logs into ExperienceMemory")
    parser.add_argument("log_file", help="Path to JSON/JSONL match log file")
    parser.add_argument("--memory", default="data/live_memory.json")
    args = parser.parse_args()
    count = ingest_match_log(args.log_file, args.memory)
    print(f"Ingested {count} match(es) into {args.memory}")
