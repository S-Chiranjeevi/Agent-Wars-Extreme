"""Hybrid portfolio agent combining Alpha-Beta + MCTS + ExperienceMemory."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent


class HybridPortfolioAgent(BaseAgent):
    """Selects Alpha-Beta (PVS+LMR) for tactical precision or MCTS for huge branching."""

    def __init__(
        self,
        name: str = "HybridChampion",
        max_depth: int = 12,
        mcts_branch_threshold: int = 36,
        memory: Optional[ExperienceMemory] = None,
    ) -> None:
        self.name = name
        self.memory = memory if memory is not None else ExperienceMemory()
        self.mcts_branch_threshold = mcts_branch_threshold
        self.alphabeta = AlphaBetaAgent(
            name=f"{name}-AB", max_depth=max_depth, memory=self.memory
        )
        self.mcts = MCTSAgent(name=f"{name}-MCTS", memory=self.memory)

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            return actions[0]

        if len(actions) > self.mcts_branch_threshold and time_limit >= 0.4:
            return self.mcts.choose_action(state, valid_actions=actions, time_limit=time_limit)
        return self.alphabeta.choose_action(state, valid_actions=actions, time_limit=time_limit)

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
