"""Live competition game state and SDK parser for AgentWars 2026.

TODO: Replace placeholder Grid-K rules with the official AgentWars 2026
game rules and SDK payload schema once revealed.
"""

from __future__ import annotations

import random
from typing import Any, Hashable, Optional

from agentwars.core.base import GameState
from agentwars.games.live_eval import evaluate_live_board

# Module-level geometry & Zobrist caches so apply_action/evaluate/order_actions avoid
# recomputing coordinates, bounds checks, and tuple hashes on every search node.
_CELL_ORDER_CACHE: dict[tuple[int, int], tuple[int, ...]] = {}
_WINDOWS_CACHE: dict[tuple[int, int, int], tuple[tuple[int, ...], ...]] = {}
_WINDOW_MASKS_CACHE: dict[tuple[int, int, int], tuple[int, ...]] = {}
_ZOBRIST_CACHE: dict[int, tuple[tuple[tuple[int, int], ...], int, tuple[int, ...]]] = {}


def _get_zobrist_table(size: int) -> tuple[tuple[tuple[int, int], ...], int, tuple[int, ...]]:
    cached = _ZOBRIST_CACHE.get(size)
    if cached is not None:
        return cached
    rng = random.Random(202600 + size)
    pieces = tuple((rng.getrandbits(64), rng.getrandbits(64)) for _ in range(size))
    player_key = rng.getrandbits(64)
    pass_keys = tuple(rng.getrandbits(64) for _ in range(8))
    table = (pieces, player_key, pass_keys)
    _ZOBRIST_CACHE[size] = table
    return table


def _get_cell_order(rows: int, cols: int) -> tuple[int, ...]:
    key = (rows, cols)
    cached = _CELL_ORDER_CACHE.get(key)
    if cached is not None:
        return cached
    cr, cc = (rows - 1) / 2.0, (cols - 1) / 2.0
    order = tuple(
        sorted(
            range(rows * cols),
            key=lambda idx: abs(idx // cols - cr) + abs(idx % cols - cc),
        )
    )
    _CELL_ORDER_CACHE[key] = order
    return order


def _get_windows(rows: int, cols: int, win_k: int) -> tuple[tuple[int, ...], ...]:
    key = (rows, cols, win_k)
    cached = _WINDOWS_CACHE.get(key)
    if cached is not None:
        return cached
    windows: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                er, ec = r + (win_k - 1) * dr, c + (win_k - 1) * dc
                if 0 <= er < rows and 0 <= ec < cols:
                    windows.append(
                        tuple((r + step * dr) * cols + c + step * dc for step in range(win_k))
                    )
    result = tuple(windows)
    _WINDOWS_CACHE[key] = result
    return result


def _get_window_masks(rows: int, cols: int, win_k: int) -> tuple[int, ...]:
    key = (rows, cols, win_k)
    cached = _WINDOW_MASKS_CACHE.get(key)
    if cached is not None:
        return cached
    masks: list[int] = []
    for window in _get_windows(rows, cols, win_k):
        mask = 0
        for idx in window:
            mask |= 1 << idx
        masks.append(mask)
    result = tuple(masks)
    _WINDOW_MASKS_CACHE[key] = result
    return result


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
        "_window_masks",
        "_plus_bits",
        "_minus_bits",
        "_zobrist",
        "_zobrist_table",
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
        bitboards: Optional[tuple[int, int]] = None,
        zobrist: Optional[int] = None,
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
        self._cell_order = _get_cell_order(rows, cols)
        self._window_masks = _get_window_masks(rows, cols, win_k)
        if bitboards is None:
            plus_bits = minus_bits = 0
            for idx, cell in enumerate(self.board):
                if cell == 1:
                    plus_bits |= 1 << idx
                elif cell == -1:
                    minus_bits |= 1 << idx
            self._plus_bits = plus_bits
            self._minus_bits = minus_bits
        else:
            self._plus_bits, self._minus_bits = bitboards

        z_table = _get_zobrist_table(rows * cols)
        self._zobrist_table = z_table
        if zobrist is None:
            pieces, player_key, pass_keys = z_table
            h = 0
            for idx, cell in enumerate(self.board):
                if cell == 1:
                    h ^= pieces[idx][0]
                elif cell == -1:
                    h ^= pieces[idx][1]
            if self._player == -1:
                h ^= player_key
            h ^= pass_keys[min(self.consecutive_passes, len(pass_keys) - 1)]
            self._zobrist = h
        else:
            self._zobrist = zobrist

    def state_key(self) -> Hashable:
        return (self.board, self._player, self.consecutive_passes)

    def tt_key(self) -> int:
        """O(1) incremental Zobrist hash for transposition table lookups."""
        return self._zobrist

    def current_player(self) -> int:
        return self._player

    def legal_actions(self) -> list[int]:
        if self.is_terminal():
            return []
        return [i for i, v in enumerate(self.board) if v == 0]

    def has_immediate_winning_move(self, player: int) -> bool:
        """Return whether ``player`` can complete a line in one placement."""
        player = normalize_player(player)
        own_bits = self._plus_bits if player == 1 else self._minus_bits
        opp_bits = self._minus_bits if player == 1 else self._plus_bits
        target = self.win_k - 1
        for window_mask in self._window_masks:
            if (window_mask & own_bits).bit_count() == target and not (window_mask & opp_bits):
                return True
        return False

    def order_actions(self, actions: list[Any]) -> list[Any]:
        """Try wins, forced blocks, and forks before positional moves in O(windows * k)."""
        if len(actions) < 2:
            return list(actions)

        # Before either side can have a near-complete line, tactical scanning
        # cannot change the ranking; keep the cheap cached center order.
        if self.moves_played < self.win_k - 1:
            action_set = set(actions)
            ordered = [action for action in self._cell_order if action in action_set]
            if len(ordered) != len(actions):
                for action in actions:
                    if action not in self._cell_order:
                        ordered.append(action)
            return ordered

        k = self.win_k
        me = self._player
        n = len(self.board)
        my_bits = self._plus_bits if me == 1 else self._minus_bits
        opp_bits = self._minus_bits if me == 1 else self._plus_bits
        occupied_bits = my_bits | opp_bits

        wins = [0] * n
        blocks = [0] * n
        forks = [0] * n
        # Bit counts evaluate each line without per-cell Python loops.
        for window_mask in self._window_masks:
            mine = (window_mask & my_bits).bit_count()
            theirs = (window_mask & opp_bits).bit_count()
            empty_count = k - mine - theirs
            if theirs == 0 and empty_count:
                empty_bits = window_mask & ~occupied_bits
                first_bit = empty_bits & -empty_bits
                if mine == k - 1 and empty_count == 1:
                    wins[first_bit.bit_length() - 1] += 1
                elif mine == k - 2 and empty_count == 2:
                    remaining = empty_bits ^ first_bit
                    forks[first_bit.bit_length() - 1] += 1
                    forks[remaining.bit_length() - 1] += 1
            elif mine == 0 and empty_count:
                if theirs == k - 1 and empty_count == 1:
                    empty_bits = window_mask & ~occupied_bits
                    blocks[empty_bits.bit_length() - 1] += 1

        action_set = set(actions)
        winning: list[Any] = []
        blocking: list[Any] = []
        fork_moves: list[Any] = []
        quiet: list[Any] = []
        for action in self._cell_order:
            if action not in action_set:
                continue
            if wins[action]:
                winning.append(action)
            elif blocks[action]:
                blocking.append(action)
            elif forks[action] >= 2:
                fork_moves.append(action)
            else:
                quiet.append(action)
        # Preserve special legal actions such as pass, if a rules variant uses them.
        ordered = winning + blocking + fork_moves + quiet
        if len(ordered) != len(actions):
            for action in actions:
                if action not in self._cell_order:
                    ordered.append(action)
        return ordered

    def encode_action(self, action: Any) -> int:
        """Convert external SDK action (`(r, c)`, `{'row': r, 'col': c}`, `'pass'`, int) to internal int."""
        if isinstance(action, bool):
            raise ValueError(f"Invalid boolean action: {action!r}")
        if action in (-1, "pass", "PASS"):
            return -1
        if isinstance(action, dict) and action.get("pass"):
            return -1
        if isinstance(action, int):
            if not (0 <= action < self.rows * self.cols):
                raise ValueError(f"Action {action} out of bounds for {self.rows}x{self.cols}")
            return action
        if isinstance(action, (tuple, list)) and len(action) == 2:
            r, c = int(action[0]), int(action[1])
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"Action {(r, c)} out of bounds for {self.rows}x{self.cols}")
            return r * self.cols + c
        if isinstance(action, dict) and "row" in action and "col" in action:
            r, c = int(action["row"]), int(action["col"])
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"Action {action!r} out of bounds for {self.rows}x{self.cols}")
            return r * self.cols + c
        raise ValueError(f"Unsupported action format: {action!r}")

    def decode_action(
        self,
        internal_action: int,
        valid_actions: Optional[list[Any]] = None,
        template: Any = None,
    ) -> Any:
        """Convert internal int action back to the caller's `valid_actions` or `template` format."""
        if valid_actions:
            for candidate in valid_actions:
                try:
                    if self.encode_action(candidate) == internal_action:
                        return candidate
                except ValueError:
                    continue
            if template is None:
                template = valid_actions[0]

        if internal_action == -1:
            if isinstance(template, str):
                return "pass"
            if isinstance(template, dict):
                return {"pass": True}
            return -1

        if not (0 <= internal_action < self.rows * self.cols):
            raise ValueError(f"Internal action {internal_action} out of bounds")

        r, c = divmod(internal_action, self.cols)
        if isinstance(template, tuple):
            return (r, c)
        if isinstance(template, list):
            return [r, c]
        if isinstance(template, dict):
            return {"row": r, "col": c}
        return internal_action

    def apply_action(self, action: Any) -> LiveGameState:
        if not isinstance(action, int) or isinstance(action, bool):
            action = self.encode_action(action)
        pieces, player_key, pass_keys = self._zobrist_table
        old_pass_k = pass_keys[min(self.consecutive_passes, len(pass_keys) - 1)]
        if action == -1:
            new_passes = self.consecutive_passes + 1
            new_pass_k = pass_keys[min(new_passes, len(pass_keys) - 1)]
            return LiveGameState(
                rows=self.rows,
                cols=self.cols,
                win_k=self.win_k,
                board=self.board,
                player=-self._player,
                moves_played=self.moves_played,
                last_move=None,
                consecutive_passes=new_passes,
                bitboards=(self._plus_bits, self._minus_bits),
                zobrist=self._zobrist ^ player_key ^ old_pass_k ^ new_pass_k,
            )

        if not (0 <= action < self.rows * self.cols):
            raise ValueError(f"Action {action} out of bounds")
        if self.board[action] != 0:
            raise ValueError(f"Cell {action} is already occupied")

        new_board = list(self.board)
        new_board[action] = self._player
        bit = 1 << action
        plus_bits = self._plus_bits | bit if self._player == 1 else self._plus_bits
        minus_bits = self._minus_bits | bit if self._player == -1 else self._minus_bits
        piece_k = pieces[action][0 if self._player == 1 else 1]
        new_zobrist = self._zobrist ^ piece_k ^ player_key ^ old_pass_k ^ pass_keys[0]
        return LiveGameState(
            rows=self.rows,
            cols=self.cols,
            win_k=self.win_k,
            board=tuple(new_board),
            player=-self._player,
            moves_played=self.moves_played + 1,
            last_move=action,
            consecutive_passes=0,
            bitboards=(plus_bits, minus_bits),
            zobrist=new_zobrist,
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
        """Fast non-linear positional and tactical score from ``player``'s view."""
        w = self._compute_winner()
        if w is not None:
            if w == player:
                return 1_000_000.0
            if w == 0:
                return 0.0
            return -1_000_000.0

        score = 0.0
        rows, cols, k, b = self.rows, self.cols, self.win_k, self.board
        own_bits = self._plus_bits if player == 1 else self._minus_bits
        opp_bits = self._minus_bits if player == 1 else self._plus_bits
        own_threats = opp_threats = 0
        own_near = opp_near = 0

        # Center control is cheap and useful in otherwise quiet positions.
        center = cols // 2
        for r in range(rows):
            cell = b[r * cols + center]
            if cell == player:
                score += 3.0
            elif cell == -player:
                score -= 3.0

        for window_mask in self._window_masks:
            mine = (window_mask & own_bits).bit_count()
            theirs = (window_mask & opp_bits).bit_count()

            if theirs == 0 and mine:
                empty = k - mine
                if empty == 1:
                    own_threats += 1
                elif empty == 2:
                    own_near += 1
                if mine == 1:
                    score += 2.0
                elif mine == 2:
                    score += 18.0
                else:
                    score += 90.0 + 25.0 * (mine - 3)
            elif mine == 0 and theirs:
                empty = k - theirs
                if empty == 1:
                    opp_threats += 1
                elif empty == 2:
                    opp_near += 1
                if theirs == 1:
                    score -= 2.4
                elif theirs == 2:
                    score -= 21.6
                else:
                    score -= 108.0 + 30.0 * (theirs - 3)

        if own_threats:
            score += 180.0 * own_threats
            if own_threats >= 2:
                score += 900.0 + 300.0 * (own_threats - 2)
        if opp_threats:
            score -= 225.0 * opp_threats
            if opp_threats >= 2:
                score -= 1_125.0 + 375.0 * (opp_threats - 2)

        score += 11.0 * own_near - 13.2 * opp_near
        # Tempo advantage: immediate threat on active player's turn is decisive
        if self._player == player:
            score += 40.0 * own_threats - 15.0 * opp_threats
        else:
            score += 15.0 * own_threats - 40.0 * opp_threats

        return score


def parse_raw_state(raw_state: Any) -> LiveGameState:
    """Parse an SDK dict/object into a LiveGameState."""
    get = raw_state.get if isinstance(raw_state, dict) else lambda k, d=None: getattr(raw_state, k, d)

    raw_board = get("board")
    if raw_board is None or not isinstance(raw_board, (list, tuple)) or len(raw_board) == 0:
        raise ValueError("raw_state 'board' must be a non-empty list or tuple")

    if isinstance(raw_board[0], (list, tuple)):
        rows = len(raw_board)
        cols = len(raw_board[0])
        if cols == 0:
            raise ValueError("raw_state 2D 'board' rows must be non-empty")
        for r_idx, row in enumerate(raw_board):
            if not isinstance(row, (list, tuple)) or len(row) != cols:
                raise ValueError(
                    f"Ragged 2D board at row {r_idx}: expected {cols} columns, "
                    f"got {len(row) if isinstance(row, (list, tuple)) else type(row).__name__}"
                )
        explicit_rows = get("rows")
        explicit_cols = get("cols")
        if explicit_rows is not None and int(explicit_rows) != rows:
            raise ValueError(f"Row count mismatch: board has {rows}, rows={explicit_rows}")
        if explicit_cols is not None and int(explicit_cols) != cols:
            raise ValueError(f"Col count mismatch: board has {cols}, cols={explicit_cols}")
        flat_board = [0 if cell in (0, None, "") else normalize_player(cell) for row in raw_board for cell in row]
    else:
        rows = int(get("rows", 3))
        cols = int(get("cols", 3))
        if rows <= 0 or cols <= 0:
            raise ValueError(f"Board dimensions must be positive, got {rows}x{cols}")
        if len(raw_board) != rows * cols:
            raise ValueError(
                f"Board length mismatch: expected {rows * cols} ({rows}x{cols}), got {len(raw_board)}"
            )
        flat_board = [0 if cell in (0, None, "") else normalize_player(cell) for cell in raw_board]

    player = normalize_player(get("player", get("current_player", 1)))
    win_k = int(get("win_k", min(rows, cols)))
    if win_k < 1 or win_k > max(rows, cols):
        raise ValueError(f"Invalid win_k={win_k} for {rows}x{cols} board")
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
