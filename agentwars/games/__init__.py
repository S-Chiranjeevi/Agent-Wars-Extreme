"""Pre-built game adapters for AgentWars."""

from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.grid_k import GridKState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState

__all__ = [
    "BreakthroughState",
    "ConnectKState",
    "GridKState",
    "NimState",
    "OthelloState",
]
