"""Live competition game state and SDK parser for AgentWars 2026.

TODO: Replace placeholder Grid-K rules with the official AgentWars 2026
game rules and SDK payload schema once revealed.
"""

from __future__ import annotations

from typing import Any, Hashable, Optional

from agentwars.core.base import GameState


def normalize_player(player_id: Any) -> int:
    """Normalize SDK player IDs (e.g., 1, 2, -1, '1', 'P1') to 1 or -1."""
    if player_id in (1, "1", "P1", "p1", "X", "x"):
        return 1
    if player_id in (-1, 2, "-1", "2", "P2", "p2", "O", "o"):
        return -1
    raise ValueError(f"Unsupported player ID: {player_id!r}")


class LiveGameState(GameState):
    """Fast, immutable-board placeholder GameState ready for live rules."""

    __slots__ = (
        "rows",
        "cols",
        "win_k",
        "board",
        "_player",
        "moves_played",
        "last_move",
        "consecutive_passes",
        "_cached_winner",
        "_winner_checked",
        "_cell_order",
    )

    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        win_k: int = 3,
        board: Optional[tuple[int, ...]] = None,
        player: int = 1,
        moves_played: int = 0,
        last_move: Optional[int] = None,
        consecutive_passes: int = 0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.win_k = win_k
        self.board = board if board is not None else (0,) * (rows * cols)
        self._player = normalize_player(player)
        self.moves_played = moves_played
        self.last_move = last_move
        self.consecutive_passes = consecutive_passes
        self._cached_winner: Optional[int] = None
        self._winner_checked = False

        cr, cc = (rows - 1) / 2.0, (cols - 1) / 2.0
        self._cell_order = tuple(
            sorted(
                range(rows * cols),
                key=lambda idx: abs(idx // cols - cr) + abs(idx % cols - cc),
            )
        )

    def state_key(self) -> Hashable:
        return (self.board, self._player, self.consecutive_passes)

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        return [i for i, v in enumerate(self.board) if v == 0]

    def order_actions(self, actions: list[Any]) -> list[Any]:
        action_set = set(actions)
        return [idx for idx in self._cell_order if idx in action_set]

    def apply_action(self, action: int) -> LiveGameState:
        if action == -1:
            return LiveGameState(
                rows=self.rows,
                cols=self.cols,
                win_k=self.win_k,
                board=self.board,
                player=-self._player,
                moves_played=self.moves_played,
                last_move=None,
                consecutive_passes=self.consecutive_passes + 1,
            )

        if not (0 <= action < self.rows * self.cols):
            raise ValueError(f"Action {action} out of bounds")
        if self.board[action] != 0:
            raise ValueError(f"Cell {action} is already occupied")

        new_board = list(self.board)
        new_board[action] = self._player
        return LiveGameState(
            rows=self.rows,
            cols=self.cols,
            win_k=self.win_k,
            board=tuple(new_board),
            player=-self._player,
            moves_played=self.moves_played + 1,
            last_move=action,
            consecutive_passes=0,
        )

    def _compute_winner(self) -> Optional[int]:
        if self._winner_checked:
            return self._cached_winner
        self._winner_checked = True

        if self.consecutive_passes >= 2:
            self._cached_winner = 0
            return 0

        if self.last_move is not None:
            r, c = divmod(self.last_move, self.cols)
            p = self.board[self.last_move]
            if p != 0 and self._check_from(r, c, p):
                self._cached_winner = p
                return p
        else:
            # Full scan fallback when constructed from raw state without last_move
            for idx, p in enumerate(self.board):
                if p != 0:
                    r, c = divmod(idx, self.cols)
                    if self._check_from(r, c, p):
                        self._cached_winner = p
                        return p

        if self.moves_played >= self.rows * self.cols or 0 not in self.board:
            self._cached_winner = 0
            return 0

        self._cached_winner = None
        return None

    def _check_from(self, r: int, c: int, p: int) -> bool:
        rows, cols, k, b = self.rows, self.cols, self.win_k, self.board
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (1, -1):
                nr, nc = r + dr * sign, c + dc * sign
                while 0 <= nr < rows and 0 <= nc < cols and b[nr * cols + nc] == p:
                    count += 1
                    if count >= k:
                        return True
                    nr += dr * sign
                    nc += dc * sign
        return False

    def is_terminal(self) -> bool:
        return self._compute_winner() is not None

    def winner(self) -> Optional[int]:
        return self._compute_winner()

    def evaluate(self, player: int) -> float:
        w = self._compute_winner()
        if w is not None:
            if w == player:
                return 1_000_000.0
            if w == 0:
                return 0.0
            return -1_000_000.0

        score = 0.0
        rows, cols, k, b = self.rows, self.cols, self.win_k, self.board
        for r in range(rows):
            for c in range(cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er = r + (k - 1) * dr
                    ec = c + (k - 1) * dc
                    if not (0 <= er < rows and 0 <= ec < cols):
                        continue
                    my_cnt = 0
                    opp_cnt = 0
                    for step in range(k):
                        cell = b[(r + step * dr) * cols + (c + step * dc)]
                        if cell == player:
                            my_cnt += 1
                        elif cell == -player:
                            opp_cnt += 1
                    if my_cnt > 0 and opp_cnt == 0:
                        score += 10.0 ** (my_cnt - 1)
                    elif opp_cnt > 0 and my_cnt == 0:
                        score -= (10.0 ** (opp_cnt - 1)) * 1.15
        return score


def parse_raw_state(raw_state: Any) -> LiveGameState:
    """Parse an SDK dict/object into a LiveGameState."""
    get = raw_state.get if isinstance(raw_state, dict) else lambda k, d=None: getattr(raw_state, k, d)

    raw_board = get("board")
    if raw_board is None:
        raise ValueError("raw_state missing 'board'")

    if raw_board and isinstance(raw_board[0], (list, tuple)):
        rows = len(raw_board)
        cols = len(raw_board[0])
        flat_board = [0 if cell in (0, None, "") else normalize_player(cell) for row in raw_board for cell in row]
    else:
        flat_board = [0 if cell in (0, None, "") else normalize_player(cell) for cell in raw_board]
        rows = get("rows", 3)
        cols = get("cols", 3)

    player = normalize_player(get("player", get("current_player", 1)))
    win_k = get("win_k", min(rows, cols))
    moves_played = get("moves_played", sum(1 for c in flat_board if c != 0))
    last_move = get("last_move", None)
    consecutive_passes = get("consecutive_passes", 0)

    return LiveGameState(
        rows=rows,
        cols=cols,
        win_k=win_k,
        board=tuple(flat_board),
        player=player,
        moves_played=moves_played,
        last_move=last_move,
        consecutive_passes=consecutive_passes,
    )
