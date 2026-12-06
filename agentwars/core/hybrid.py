"""Hybrid portfolio agent combining Alpha-Beta + MCTS + ExperienceMemory."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.metrics import SearchMetrics
from agentwars.core.minimax import AlphaBetaAgent

_DEFAULT_TUNED_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "tuned_params.json"
)


class HybridPortfolioAgent(BaseAgent):
    """Selects Opening Book, Alpha-Beta (PVS+LMR+NMP), or MCTS (RAVE+PW)."""

    def __init__(
        self,
        name: str = "HybridChampion",
        max_depth: int = 12,
        mcts_branch_threshold: Optional[int] = None,
        endgame_threshold: Optional[int] = None,
        memory: Optional[ExperienceMemory] = None,
        tuned_params_path: Optional[str | Path] = _DEFAULT_TUNED_PATH,
    ) -> None:
        self.name = name
        self.memory = memory if memory is not None else ExperienceMemory()

        branch_thresh = 36
        endgame_thresh = 10
        mcts_exp = 1.414
        mcts_depth = 40

        if tuned_params_path is not None:
            p = Path(tuned_params_path)
            if p.exists():
                try:
                    cfg = json.loads(p.read_text(encoding="utf-8"))
                    hyb = cfg.get("hybrid", {})
                    mcts_cfg = cfg.get("mcts", {})
                    branch_thresh = int(hyb.get("mcts_branch_threshold", branch_thresh))
                    endgame_thresh = int(hyb.get("endgame_threshold", endgame_thresh))
                    mcts_exp = float(mcts_cfg.get("exploration", mcts_exp))
                    mcts_depth = int(mcts_cfg.get("rollout_depth", mcts_depth))
                except (OSError, ValueError, TypeError):
                    pass

        self.mcts_branch_threshold = (
            mcts_branch_threshold if mcts_branch_threshold is not None else branch_thresh
        )
        self.endgame_threshold = (
            endgame_threshold if endgame_threshold is not None else endgame_thresh
        )
        self.alphabeta = AlphaBetaAgent(
            name=f"{name}-AB", max_depth=max_depth, memory=self.memory
        )
        self.mcts = MCTSAgent(
            name=f"{name}-MCTS",
            exploration=mcts_exp,
            rollout_depth=mcts_depth,
            memory=self.memory,
        )
        self.last_search = SearchMetrics(engine="hybrid")

    def _remaining_cells(self, state: GameState, num_actions: int) -> int:
        board = getattr(state, "board", None)
        if isinstance(board, tuple):
            return board.count(0)
        return num_actions

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        started = time.perf_counter()
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            self.last_search = SearchMetrics(
                engine="trivial", elapsed_seconds=time.perf_counter() - started
            )
            return actions[0]

        # 1. Instant <1ms opening book shortcut via ExperienceMemory
        book_move = self.memory.suggest_book_move(state.state_key(), actions)
        if book_move is not None and book_move in actions:
            self.last_search = SearchMetrics(
                engine="book", elapsed_seconds=time.perf_counter() - started
            )
            return book_move

        # 2. Dynamic endgame handoff: force exact Alpha-Beta once branching/empty cells drop
        remaining = self._remaining_cells(state, len(actions))
        if len(actions) <= self.endgame_threshold or remaining <= self.endgame_threshold:
            agent: BaseAgent = self.alphabeta
        elif len(actions) > self.mcts_branch_threshold and time_limit >= 0.4:
            agent = self.mcts
        else:
            agent = self.alphabeta

        action = agent.choose_action(state, valid_actions=actions, time_limit=time_limit)
        metrics = agent.last_search
        self.last_search = SearchMetrics(
            engine=metrics.engine,
            nodes=metrics.nodes,
            completed_depth=metrics.completed_depth,
            iterations=metrics.iterations,
            elapsed_seconds=time.perf_counter() - started,
        )
        return action

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
