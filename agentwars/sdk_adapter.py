"""Drop-in SDK adapter for AgentWars 2026 competition day.

Tomorrow when the SDK is revealed:
1. Implement `parse_state(raw_state) -> GameState` for the announced game.
2. Point the SDK's `play(state, valid_actions)` callback to `CompetitionRunner.play(...)`.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent

logger = logging.getLogger("agentwars.sdk")


class CompetitionRunner:
    """Crash-proof wrapper around any BaseAgent for live competition matches."""

    def __init__(
        self,
        parser: Callable[[Any], GameState],
        agent: Optional[BaseAgent] = None,
        memory_path: str = "data/live_memory.json",
        time_limit: float = 3.5,
        my_player: int = 1,
    ) -> None:
        self.parser = parser
        self.memory = ExperienceMemory(memory_path)
        self.agent = agent if agent is not None else AlphaBetaAgent(memory=self.memory)
        self.time_limit = time_limit
        self.my_player = my_player
        self._history: list[tuple[Hashable, Any, int]] = []

    def reset_match(self, my_player: int = 1) -> None:
        self.my_player = my_player
        self._history = []

    def play(self, raw_state: Any, valid_actions: list[Any]) -> Any:
        """Safe entry point to wire directly into the competition SDK's play()."""
        if not valid_actions:
            return None
        try:
            state = self.parser(raw_state)
            action = self.agent.choose_action(
                state, valid_actions=valid_actions, time_limit=self.time_limit
            )
            if action not in valid_actions:
                logger.warning("Agent returned invalid action %r; falling back.", action)
                action = valid_actions[0]
            self._history.append((state.state_key(), action, state.current_player()))
            return action
        except Exception as exc:
            logger.exception("Error in play(); returning safe fallback: %s", exc)
            return valid_actions[0]

    def finish_match(self, winner: Optional[int]) -> None:
        """Call at match end so the agent learns from wins/losses."""
        if self._history:
            self.agent.on_game_end(self._history, winner, self.my_player)
            self._history = []
