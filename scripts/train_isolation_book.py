"""Train a D4-folded, obstacle-aware opening book for Isolation Arena.

The output is intentionally a normal ``ExperienceMemory`` JSON file: it can be
inspected, pruned, and merged with the rest of the team's books without a
special runtime dependency.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Hashable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.isolation_arena import Action, IsolationFullState

DEFAULT_OUTPUT = REPO_ROOT / "agentwars" / "data" / "isolation_opening_book.json"
# Twelve fixed, seed-derived layouts (four each for 2, 4, and 6 obstacles).
# Replaying them is essential: a confidence-filtered opening book needs repeat
# evidence for the same canonical opening, not one observation per layout.
LAYOUT_SPECS = tuple(
    (20_260_000 + index, 1 + index // 4) for index in range(12)
)


def _board_key(state: IsolationFullState, player: int) -> Hashable:
    """Encode all board-local opening facts before D4 canonicalization."""
    board = [0] * 81
    for cell in range(81):
        bit = 1 << cell
        value = 0
        if state.obstacles & bit:
            value |= 1
        if state.trails & bit:
            value |= 2
        if state.bomb_pickup_active and cell == 40:
            value |= 4
        if state.placed_bomb_cell == cell:
            value |= 8
        if state.pos_a == cell:
            value |= 16
        if state.pos_b == cell:
            value |= 32
        board[cell] = value
    # The board carries geometry; the remaining fields distinguish turn and
    # public bomb state without merging materially different openings.
    return (
        tuple(board), state.turn, state.bomb_owner,
        state.placed_bomb_placed_turn, state.placed_bomb_blast_turn, player,
    )


def _play_opening_game(
    seed: int, obstacle_pairs: int, time_limit: float, explorer: int,
) -> tuple[int | None, list[tuple[Hashable, Action, int]]]:
    state = IsolationFullState.new_random(seed=seed, num_obstacle_pairs=obstacle_pairs)
    agents = {1: IsolationMasterAgent(max_depth=4), -1: IsolationMasterAgent(max_depth=4)}
    rng = random.Random(seed ^ (explorer << 9))
    history: list[tuple[Hashable, Action, int]] = []

    for _ in range(120):
        if state.winner is not None:
            break
        actions: dict[int, Action] = {}
        for player in (1, -1):
            obs = state.to_observation(player)
            legal = state.legal_actions(player)
            action = agents[player].choose_action_from_obs(
                obs, valid_actions=legal, time_limit=time_limit
            )
            # Controlled exploration breaks perfect mirror openings while still
            # playing the same policy on both sides.  It is seeded and limited
            # to the first six turns, where the book needs diverse examples.
            if player == explorer and state.turn <= 6 and rng.random() < 0.18:
                action = rng.choice(legal)
            actions[player] = action
            if state.turn <= 6:
                history.append((_board_key(state, player), actions[player], player))
        state.step(actions[1], actions[-1])
    return state.winner, history


def _retain_proven(memory: ExperienceMemory, min_visits: int, min_win_rate: float) -> int:
    """Keep only book moves with a conservative Wilson lower bound."""
    retained = 0
    filtered = {}
    for state_key, action_map in memory._table.items():
        good = {
            action: stats
            for action, stats in action_map.items()
            if stats.visits >= min_visits
            and stats.wilson_lower_bound() >= min_win_rate
            and not (stats.losses >= 2 and stats.wins == 0 and stats.draws == 0)
        }
        if good:
            filtered[state_key] = good
            retained += len(good)
    memory._table = filtered
    return retained


def train_isolation_book(
    games: int = 180,
    time_limit: float = 0.03,
    output: Path = DEFAULT_OUTPUT,
    min_visits: int = 3,
    min_win_rate: float = 0.52,
    max_entries: int = 5000,
) -> ExperienceMemory:
    """Self-play turns 1-6 over balanced 2/4/6-obstacle layouts."""
    memory = ExperienceMemory(board_shape=(9, 9), action_mode="cell")
    wins = draws = 0
    for game in range(games):
        # Cycle the fixed symmetric suite for repeatable evidence.  The game
        # constructor uses 1/2/3 mirrored obstacle pairs (2/4/6 obstacles).
        seed, obstacle_pairs = LAYOUT_SPECS[game % len(LAYOUT_SPECS)]
        explorer = 1 if (game // len(LAYOUT_SPECS)) % 2 == 0 else -1
        winner, history = _play_opening_game(
            seed, obstacle_pairs, time_limit, explorer,
        )
        memory.record_game(history, winner, my_player=1)
        memory.record_game(history, winner, my_player=-1)
        if winner == 0 or winner is None:
            draws += 1
        else:
            wins += 1

    retained = _retain_proven(memory, min_visits, min_win_rate)
    memory.prune_memory(max_entries=max_entries)
    output.parent.mkdir(parents=True, exist_ok=True)
    memory.save(str(output))
    print(
        f"saved={output} states={len(memory)} moves={retained} "
        f"decisive_games={wins} draws={draws}"
    )
    return memory


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a D4 Isolation Arena opening book")
    parser.add_argument("--games", type=int, default=180)
    parser.add_argument("--time-limit", type=float, default=0.03)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-visits", type=int, default=3)
    parser.add_argument("--min-win-rate", type=float, default=0.52)
    parser.add_argument("--max-entries", type=int, default=5000)
    args = parser.parse_args()
    train_isolation_book(
        games=args.games, time_limit=args.time_limit, output=args.out,
        min_visits=args.min_visits, min_win_rate=args.min_win_rate,
        max_entries=args.max_entries,
    )


if __name__ == "__main__":
    main()
