"""Drop-in SDK adapter for AgentWars 2026 competition day.

Tomorrow when the SDK is revealed:
1. Implement `parse_state(raw_state) -> GameState` for the announced game.
2. Point the SDK's `play(state, valid_actions)` callback to `CompetitionRunner.play(...)`.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from typing import Any, Callable, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory

logger = logging.getLogger("agentwars.sdk")


class CompetitionRunner:
    """Crash-proof wrapper around any BaseAgent for live competition matches."""

    def __init__(
        self,
        parser: Callable[[Any], GameState],
        agent: Optional[BaseAgent] = None,
        memory_path: str = "data/live_memory.json",
        time_limit: float = 3.4,
        hard_timeout_slack: float = 0.25,
        my_player: int = 1,
    ) -> None:
        self.parser = parser
        self.memory = ExperienceMemory(memory_path)
        self.agent = agent if agent is not None else HybridPortfolioAgent(memory=self.memory)
        self.time_limit = time_limit
        self.hard_timeout_slack = hard_timeout_slack
        self.my_player = my_player
        self._history: list[tuple[Hashable, Any, int]] = []
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="agentwars-play"
        )
        self._busy_lock = threading.Lock()

    def reset_match(self, my_player: int = 1) -> None:
        self.my_player = my_player
        self._history = []
        logger.info("Match reset | my_player=%s", my_player)

    def _decide(self, raw_state: Any, valid_actions: list[Any]) -> tuple[Any, Optional[Hashable], int]:
        try:
            state = self.parser(raw_state)
            action = self.agent.choose_action(
                state, valid_actions=valid_actions, time_limit=self.time_limit
            )
            return action, state.state_key(), state.current_player()
        finally:
            self._busy_lock.release()

    def play(self, raw_state: Any, valid_actions: list[Any]) -> Any:
        """Safe entry point to wire directly into the competition SDK's play()."""
        if not valid_actions:
            return None

        t0 = time.perf_counter()
        fallback = valid_actions[0]

        if not self._busy_lock.acquire(blocking=False):
            logger.warning(
                "Previous search still unwinding; returning instant fallback=%r",
                fallback,
            )
            return fallback

        submitted = False
        try:
            future = self._executor.submit(self._decide, raw_state, valid_actions)
            submitted = True
            try:
                action, state_key, player = future.result(
                    timeout=max(0.05, self.time_limit + self.hard_timeout_slack)
                )
            except concurrent.futures.TimeoutError:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.error(
                    "Hard timeout exceeded (%.1f ms); returning fallback=%r | raw_state=%r",
                    elapsed_ms,
                    fallback,
                    raw_state,
                )
                return fallback

            if action not in valid_actions:
                logger.warning(
                    "Agent returned invalid action %r (valid=%r); falling back to %r",
                    action,
                    valid_actions,
                    fallback,
                )
                action = fallback

            if state_key is not None:
                self._history.append((state_key, action, player))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Turn complete | move=%r | elapsed_ms=%.2f | raw_state=%r",
                action,
                elapsed_ms,
                raw_state,
            )
            return action
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.exception(
                "Error in play() after %.1f ms; returning fallback=%r: %s",
                elapsed_ms,
                fallback,
                exc,
            )
            return fallback
        finally:
            if not submitted:
                self._busy_lock.release()

    def finish_match(self, winner: Optional[int]) -> None:
        """Call at match end so the agent learns from wins/losses."""
        if self._history:
            self.agent.on_game_end(self._history, winner, self.my_player)
            logger.info(
                "Match finished | winner=%s | my_player=%s | moves_recorded=%d",
                winner,
                self.my_player,
                len(self._history),
            )
            self._history = []

    def close(self) -> None:
        self._executor.shutdown(wait=False)
