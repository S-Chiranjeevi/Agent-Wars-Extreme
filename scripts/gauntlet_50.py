"""50-Opponent Adversarial Gauntlet with multi-round online mistake learning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.opponents import build_50_opponents, build_elite_50_opponents
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState

ALL_GAMES = (
    "live3",
    "live5",
    "gomoku9",
    "connect4",
    "connect7",
    "othello",
    "breakthrough",
    "dotsboxes",
    "mancala",
    "nim",
)


def make_factory(game: str):
    factories = {
        "live3": lambda: LiveGameState(3, 3, 3),
        "live5": lambda: LiveGameState(5, 5, 4),
        "gomoku9": lambda: LiveGameState(9, 9, 5),
        "connect4": lambda: ConnectKState(6, 7, 4),
        "connect7": lambda: ConnectKState(7, 9, 5),
        "othello": lambda: OthelloState(6),
        "breakthrough": lambda: BreakthroughState(6, 6),
        "dotsboxes": lambda: DotsAndBoxesState(3, 3),
        "mancala": lambda: MancalaState(),
        "nim": lambda: NimState((3, 5, 7)),
    }
    if game not in factories:
        raise ValueError(f"Unknown game: {game}")
    return factories[game]


def run_gauntlet(
    game: str = "connect4",
    rounds: int = 2,
    games_per_bot: int = 2,
    time_limit: float = 0.08,
    memory_path: str = "data/live_memory.json",
    elite: bool = False,
) -> dict[str, float]:
    factory = make_factory(game)
    mem = ExperienceMemory(memory_path)
    champion = HybridPortfolioAgent(name="HybridChampion", max_depth=16, memory=mem)
    opponents = build_elite_50_opponents() if elite else build_50_opponents()
    tier = "ELITE-50" if elite else "50-BOT"

    last_wr = 0.0
    for rnd in range(1, rounds + 1):
        tot_w = tot_d = tot_l = 0
        avg_latencies: list[float] = []
        max_lat = 0.0
        tough_bots: list[str] = []

        for opp in opponents:
            st = run_arena(
                factory,
                champion,
                opp,
                num_games=games_per_bot,
                time_limit=time_limit,
                learn=True,
            )
            tot_w += st.p1_wins
            tot_d += st.draws
            tot_l += st.p2_wins
            avg_latencies.append(st.p1_avg_ms)
            max_lat = max(max_lat, st.p1_max_ms)
            if st.p2_wins > st.p1_wins:
                tough_bots.append(f"{opp.name}({st.p1_wins}-{st.draws}-{st.p2_wins})")

        mem.prune_memory(max_entries=50_000)
        mem.save(memory_path)

        total_games = tot_w + tot_d + tot_l
        last_wr = (tot_w + 0.5 * tot_d) / max(1, total_games)
        mean_ms = sum(avg_latencies) / max(1, len(avg_latencies))
        print(
            f"{tier} Round {rnd}/{rounds} [{game}, {total_games} games]: "
            f"W={tot_w} D={tot_d} L={tot_l} | WinRate={last_wr:.1%} | "
            f"avg={mean_ms:.2f}ms max={max_lat:.2f}ms | mem_states={len(mem)}"
        )
        if tough_bots:
            print(f"  Losses against: {', '.join(tough_bots[:8])}")
    return {"win_rate": last_wr, "learned_states": float(len(mem))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="50-Opponent Adversarial Gauntlet")
    parser.add_argument(
        "--game",
        default="connect4",
        choices=list(ALL_GAMES) + ["all"],
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--games-per-bot", type=int, default=2)
    parser.add_argument("--time-limit", type=float, default=0.08)
    parser.add_argument("--memory", default="data/live_memory.json")
    parser.add_argument("--elite", action="store_true", help="Use 50 Elite opponents")
    args = parser.parse_args()

    targets = ALL_GAMES if args.game == "all" else (args.game,)
    for g in targets:
        run_gauntlet(
            game=g,
            rounds=args.rounds,
            games_per_bot=args.games_per_bot,
            time_limit=args.time_limit,
            memory_path=args.memory,
            elite=args.elite,
        )
