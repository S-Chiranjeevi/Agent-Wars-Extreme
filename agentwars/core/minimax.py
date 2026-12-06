"""Iterative-deepening Alpha-Beta search engine with TT, killers, and memory."""

from __future__ import annotations

import math
import time
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.memory import ExperienceMemory

EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

WIN_SCORE = 1_000_000.0


class _SearchTimeout(Exception):
    """Raised internally when the search time budget is exhausted."""


class AlphaBetaAgent(BaseAgent):
    """Fast iterative-deepening Negamax + Alpha-Beta agent with mistake memory."""

    def __init__(
        self,
        name: str = "AlphaBetaAgent",
        max_depth: int = 12,
        tt_capacity: int = 200_000,
        memory: Optional[ExperienceMemory] = None,
    ) -> None:
        self.name = name
        self.max_depth = max_depth
        self.tt_capacity = tt_capacity
        self.memory = memory if memory is not None else ExperienceMemory()

        # Transposition table: key -> (depth, flag, value, best_action)
        self._tt: dict[Hashable, tuple[int, int, float, Any]] = {}
        # Killer moves per ply: ply -> [action1, action2]
        self._killers: dict[int, list[Any]] = {}
        # History heuristic: action_repr -> score
        self._history: dict[str, int] = {}

        self._nodes = 0
        self._deadline = 0.0
        self._root_player = 1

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

        start = time.perf_counter()
        # Reserve a tiny safety buffer so we never exceed server timeout
        budget = max(0.05, time_limit - 0.05)
        self._deadline = start + budget
        self._nodes = 0
        self._root_player = state.current_player()

        ordered = state.order_actions(actions)
        root_key = state.state_key()

        # 1. Instant 1-ply win check (<1ms)
        for act in ordered:
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == self._root_player:
                return act

        # 2. Avoid known fatal mistakes from previous games if safe alternatives exist
        safe_actions = [
            a for a in ordered if not self.memory.is_known_mistake(root_key, a)
        ]
        search_actions = safe_actions if safe_actions else ordered
        # Prioritize proven winning opening moves from ExperienceMemory
        search_actions = sorted(
            search_actions,
            key=lambda a: self.memory.get_bias(root_key, a),
            reverse=True,
        )

        best_action = search_actions[0]
        best_score = -math.inf

        if len(self._tt) > self.tt_capacity:
            self._tt.clear()
        self._killers.clear()

        # 3. Iterative deepening
        for depth in range(1, self.max_depth + 1):
            if time.perf_counter() >= self._deadline:
                break
            try:
                cur_best_act, cur_best_val = self._search_root(
                    state, search_actions, depth
                )
                best_action = cur_best_act
                best_score = cur_best_val
                # Re-order root actions so PV move is searched first next iteration
                if best_action in search_actions:
                    search_actions = [best_action] + [
                        a for a in search_actions if a != best_action
                    ]
                # Stop early if a forced win is found
                if best_score >= WIN_SCORE - 1000:
                    break
            except _SearchTimeout:
                break

        return best_action

    def _search_root(
        self, state: GameState, actions: list[Any], depth: int
    ) -> tuple[Any, float]:
        alpha = -math.inf
        beta = math.inf
        best_act = actions[0]
        best_val = -math.inf
        root_key = state.state_key()

        for act in actions:
            self._check_time()
            nxt = state.apply_action(act)
            if nxt.current_player() == state.current_player():
                val = self._negamax(nxt, depth - 1, alpha, beta, 1)
            else:
                val = -self._negamax(nxt, depth - 1, -beta, -alpha, 1)

            # Tie-break & opening-book bias from ExperienceMemory
            val += self.memory.get_bias(root_key, act) * 0.01

            if val > best_val:
                best_val = val
                best_act = act
            if val > alpha:
                alpha = val

        self._tt[root_key] = (depth, EXACT, best_val, best_act)
        return best_act, best_val

    def _negamax(
        self,
        state: GameState,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        self._nodes += 1
        if (self._nodes & 255) == 0:
            self._check_time()

        player = state.current_player()

        if state.is_terminal():
            w = state.winner()
            if w == player:
                return WIN_SCORE - ply
            if w == 0 or w is None:
                return 0.0
            return -WIN_SCORE + ply

        if depth <= 0:
            return state.evaluate(player)

        alpha_orig = alpha
        key = state.state_key()
        tt_entry = self._tt.get(key)
        tt_move = None
        if tt_entry is not None:
            tt_depth, tt_flag, tt_val, tt_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == EXACT:
                    return tt_val
                if tt_flag == LOWERBOUND:
                    alpha = max(alpha, tt_val)
                elif tt_flag == UPPERBOUND:
                    beta = min(beta, tt_val)
                if alpha >= beta:
                    return tt_val

        actions = self._order_moves(state, state.legal_actions(), tt_move, ply)
        if not actions:
            return state.evaluate(player)

        best_val = -math.inf
        best_act = actions[0]

        for act in actions:
            nxt = state.apply_action(act)
            if nxt.current_player() == player:
                val = self._negamax(nxt, depth - 1, alpha, beta, ply + 1)
            else:
                val = -self._negamax(nxt, depth - 1, -beta, -alpha, ply + 1)

            if val > best_val:
                best_val = val
                best_act = act
            if val > alpha:
                alpha = val
            if alpha >= beta:
                self._record_killer(ply, act)
                self._record_history(act, depth)
                break

        if best_val <= alpha_orig:
            flag = UPPERBOUND
        elif best_val >= beta:
            flag = LOWERBOUND
        else:
            flag = EXACT

        if len(self._tt) < self.tt_capacity:
            self._tt[key] = (depth, flag, best_val, best_act)

        return best_val

    def _order_moves(
        self,
        state: GameState,
        actions: list[Any],
        tt_move: Any,
        ply: int,
    ) -> list[Any]:
        ordered = state.order_actions(actions)
        killers = self._killers.get(ply, ())
        history = self._history

        def priority(act: Any) -> tuple[int, int]:
            if act == tt_move:
                return (3, 0)
            if act in killers:
                return (2, 0)
            return (1, history.get(repr(act), 0))

        return sorted(ordered, key=priority, reverse=True)

    def _record_killer(self, ply: int, action: Any) -> None:
        slots = self._killers.setdefault(ply, [])
        if action not in slots:
            slots.insert(0, action)
            if len(slots) > 2:
                slots.pop()

    def _record_history(self, action: Any, depth: int) -> None:
        k = repr(action)
        self._history[k] = self._history.get(k, 0) + depth * depth

    def _check_time(self) -> None:
        if time.perf_counter() >= self._deadline:
            raise _SearchTimeout()

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
