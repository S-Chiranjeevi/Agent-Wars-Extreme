"""Othello / Reversi game state (supports 6x6 and 8x8)."""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState

_DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


class OthelloState(GameState):
    """Standard Othello/Reversi on an even `size x size` board (default 6x6)."""

    def __init__(
        self,
        size: int = 6,
        board: Optional[tuple[int, ...]] = None,
        player: int = 1,
        consecutive_passes: int = 0,
    ) -> None:
        self.size = size
        if board is None:
            b = [0] * (size * size)
            mid = size // 2
            b[(mid - 1) * size + (mid - 1)] = -1
            b[(mid - 1) * size + mid] = 1
            b[mid * size + (mid - 1)] = 1
            b[mid * size + mid] = -1
            self.board = tuple(b)
        else:
            self.board = board
        self._player = player
        self.consecutive_passes = consecutive_passes
        self._legal_cache: Optional[list[int]] = None

    def state_key(self) -> Hashable:
        return (self.board, self._player)

    def current_player(self) -> int:
        return self._player

    def _flips_for(self, idx: int, player: int) -> list[int]:
        if self.board[idx] != 0:
            return []
        size = self.size
        r, c = divmod(idx, size)
        opp = -player
        all_flips: list[int] = []
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            line: list[int] = []
            while 0 <= nr < size and 0 <= nc < size:
                pos = nr * size + nc
                cell = self.board[pos]
                if cell == opp:
                    line.append(pos)
                elif cell == player:
                    if line:
                        all_flips.extend(line)
                    break
                else:
                    break
                nr += dr
                nc += dc
        return all_flips

    def legal_actions(self) -> list[int]:
        if self._legal_cache is not None:
            return self._legal_cache
        moves = [
            i for i in range(self.size * self.size) if self._flips_for(i, self._player)
        ]
        if not moves:
            # -1 represents a pass move when no flips are available
            moves = [-1]
        self._legal_cache = moves
        return moves

    def order_actions(self, actions: list[Any]) -> list[Any]:
        s = self.size
        corners = {0, s - 1, s * (s - 1), s * s - 1}
        return sorted(actions, key=lambda a: (1 if a in corners else 0), reverse=True)

    def apply_action(self, action: int) -> OthelloState:
        if action == -1:
            return OthelloState(
                size=self.size,
                board=self.board,
                player=-self._player,
                consecutive_passes=self.consecutive_passes + 1,
            )
        flips = self._flips_for(action, self._player)
        new_board = list(self.board)
        new_board[action] = self._player
        for pos in flips:
            new_board[pos] = self._player
        return OthelloState(
            size=self.size,
            board=tuple(new_board),
            player=-self._player,
            consecutive_passes=0,
        )

    def is_terminal(self) -> bool:
        if self.consecutive_passes >= 2:
            return True
        if 0 not in self.board:
            return True
        # Terminal if neither player has any real move
        has_cur = any(self._flips_for(i, self._player) for i in range(self.size * self.size))
        if has_cur:
            return False
        has_opp = any(self._flips_for(i, -self._player) for i in range(self.size * self.size))
        return not has_opp

    def winner(self) -> Optional[int]:
        if not self.is_terminal():
            return None
        diff = sum(self.board)
        if diff > 0:
            return 1
        if diff < 0:
            return -1
        return 0

    def evaluate(self, player: int) -> float:
        w = self.winner()
        if w is not None:
            if w == player:
                return 1_000_000.0
            if w == 0:
                return 0.0
            return -1_000_000.0

        s = self.size
        corners = (0, s - 1, s * (s - 1), s * s - 1)
        corner_score = sum(self.board[c] * player for c in corners) * 25.0
        disc_diff = sum(self.board) * player
        return corner_score + disc_diff
