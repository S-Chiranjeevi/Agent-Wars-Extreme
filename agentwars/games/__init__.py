"""Pre-built game adapters for AgentWars."""

from agentwars.games.connect_k import ConnectKState
from agentwars.games.grid_k import GridKState
from agentwars.games.othello import OthelloState

__all__ = ["ConnectKState", "GridKState", "OthelloState"]
