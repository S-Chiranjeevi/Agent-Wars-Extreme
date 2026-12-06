"""Time-budgeted Monte Carlo Tree Search (MCTS) agent with mistake memory."""

from __future__ import annotations

import math
import random
import time
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.memory import ExperienceMemory


class _MCTSNode:
    __slots__ = (
        "state",
        "parent",
        "action",
        "player_who_moved",
        "children",
        "untried_actions",
        "wins",
        "visits",
    )

    def __init__(
        self,
        state: GameState,
        parent: Optional[_MCTSNode] = None,
        action: Any = None,
        player_who_moved: Optional[int] = None,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.player_who_moved = player_who_moved
        self.children: list[_MCTSNode] = []
        self.untried_actions: list[Any] = (
            []
            if state.is_terminal()
            else list(reversed(state.order_actions(state.legal_actions())))
        )
        self.wins: float = 0.0
        self.visits: int = 0

    def ucb1_select(self, exploration: float) -> _MCTSNode:
        log_n = math.log(self.visits)
        return max(
            self.children,
            key=lambda c: (c.wins / c.visits)
            + exploration * math.sqrt(log_n / c.visits),
        )


class MCTSAgent(BaseAgent):
    """UCB1 MCTS agent for high-branching-factor games."""

    def __init__(
        self,
        name: str = "MCTSAgent",
        exploration: float = 1.414,
        rollout_depth: int = 40,
        memory: Optional[ExperienceMemory] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.name = name
        self.exploration = exploration
        self.rollout_depth = rollout_depth
        self.memory = memory if memory is not None else ExperienceMemory()
        self._rng = random.Random(seed)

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

        deadline = time.perf_counter() + max(0.0, time_limit - 0.05)
        root_player = state.current_player()
        root_key = state.state_key()

        # Immediate 1-ply win check
        for act in state.order_actions(actions):
            if time.perf_counter() >= deadline:
                return actions[0]
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == root_player:
                return act

        root = _MCTSNode(state=state)

        # Filter out known fatal mistakes if safe alternatives exist
        safe = [a for a in root.untried_actions if not self.memory.is_known_mistake(root_key, a)]
        if safe:
            root.untried_actions = safe

        while time.perf_counter() < deadline:
            node = root
            # 1. Selection
            while not node.untried_actions and node.children:
                node = node.ucb1_select(self.exploration)

            # 2. Expansion
            if node.untried_actions:
                act = node.untried_actions.pop()
                mover = node.state.current_player()
                nxt_state = node.state.apply_action(act)
                child = _MCTSNode(
                    state=nxt_state,
                    parent=node,
                    action=act,
                    player_who_moved=mover,
                )
                node.children.append(child)
                node = child

            # 3. Rollout (fast random/heuristic simulation)
            winner = self._simulate(node.state, root_player, deadline)

            # 4. Backpropagation
            cur: Optional[_MCTSNode] = node
            while cur is not None:
                cur.visits += 1
                if cur.player_who_moved is not None:
                    if winner == cur.player_who_moved:
                        cur.wins += 1.0
                    elif winner == 0 or winner is None:
                        cur.wins += 0.5
                cur = cur.parent

        if not root.children:
            return actions[0]

        # Select most visited child (with ExperienceMemory tie-breaker)
        best_child = max(
            root.children,
            key=lambda c: c.visits + self.memory.get_bias(root_key, c.action) * 0.5,
        )
        return best_child.action

    def _simulate(
        self,
        state: GameState,
        root_player: int,
        deadline: float = math.inf,
    ) -> Optional[int]:
        cur = state
        steps = 0
        while not cur.is_terminal() and steps < self.rollout_depth:
            if time.perf_counter() >= deadline:
                break
            legal = cur.legal_actions()
            if not legal:
                break
            ordered = cur.order_actions(legal)

            # Use domain move ordering, then recognize immediate wins among the
            # highest-priority candidates before sampling a biased rollout move.
            winning_action = None
            for action in ordered[:8]:
                if time.perf_counter() >= deadline:
                    break
                nxt = cur.apply_action(action)
                if nxt.is_terminal() and nxt.winner() == cur.current_player():
                    winning_action = action
                    break

            if winning_action is not None:
                cur = cur.apply_action(winning_action)
            else:
                cur = cur.apply_action(self._rng.choice(ordered[:4]))
            steps += 1

        if cur.is_terminal():
            return cur.winner()

        # Heuristic cutoff if rollout depth reached
        score = cur.evaluate(root_player)
        if score > 0:
            return root_player
        if score < 0:
            return -root_player
        return 0

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
