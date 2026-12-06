"""Persistent experience memory for mistake avoidance and opening book."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Hashable, Optional


@dataclass
class ActionStats:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    penalty: float = 0.0

    @property
    def visits(self) -> int:
        return self.wins + self.losses + self.draws

    def win_rate(self) -> float:
        total = self.visits
        if total == 0:
            return 0.5
        return (self.wins + 0.5 * self.draws) / total

    def score_bias(self) -> float:
        """Return a bounded heuristic bias: positive for winning lines, negative for mistakes."""
        if self.visits == 0 and self.penalty == 0.0:
            return 0.0
        wr = self.win_rate()
        raw = (wr - 0.5) * min(self.visits, 10) * 2.0 - min(self.penalty * 0.2, 6.0)
        return max(-10.0, min(10.0, raw))


class ExperienceMemory:
    """Stores state-action outcomes to avoid repeating losing mistakes."""

    def __init__(self, filepath: Optional[str] = None) -> None:
        self.filepath = filepath
        # Map: str(state_key) -> { str(action): ActionStats }
        self._table: dict[str, dict[str, ActionStats]] = {}
        # Store raw action mapping per key so we can match non-string actions
        if filepath and os.path.exists(filepath):
            self.load(filepath)

    @staticmethod
    def _k(state_key: Hashable) -> str:
        return repr(state_key)

    @staticmethod
    def _a(action: Any) -> str:
        return repr(action)

    def get_bias(self, state_key: Hashable, action: Any) -> float:
        sk = self._k(state_key)
        ak = self._a(action)
        stats = self._table.get(sk, {}).get(ak)
        if stats is None:
            return 0.0
        return stats.score_bias()

    def is_known_mistake(self, state_key: Hashable, action: Any, threshold: float = 35.0) -> bool:
        """Return True only when repeated losses prove this move is a blunder."""
        sk = self._k(state_key)
        ak = self._a(action)
        stats = self._table.get(sk, {}).get(ak)
        if stats is None:
            return False
        if stats.wins > 0 or stats.draws > 0:
            return False
        return stats.losses >= 3 or (stats.losses >= 2 and stats.penalty >= threshold)

    def record_game(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        """Update stats from a completed game's [(state_key, action, player), ...]."""
        my_moves = [(sk, act) for (sk, act, pl) in history if pl == my_player]
        if not my_moves:
            return

        total_my_moves = len(my_moves)
        for idx, (sk, act) in enumerate(my_moves):
            sk_s = self._k(sk)
            ak_s = self._a(act)
            state_map = self._table.setdefault(sk_s, {})
            stats = state_map.setdefault(ak_s, ActionStats())

            if winner == my_player:
                stats.wins += 1
                # Decay any old penalty if this move actually won
                stats.penalty = max(0.0, stats.penalty * 0.5)
            elif winner == 0 or winner is None:
                stats.draws += 1
            else:
                stats.losses += 1
                # Later moves in a losing game are weighted more heavily as blunders
                recency_weight = (idx + 1) / total_my_moves
                stats.penalty += 20.0 * (recency_weight ** 2)

        if self.filepath:
            self.save(self.filepath)

    def prune_memory(self, max_entries: int = 50_000) -> int:
        """Keep at most `max_entries` state keys ranked by total visits and penalty."""
        if max_entries <= 0:
            removed = len(self._table)
            self._table.clear()
            return removed
        if len(self._table) <= max_entries:
            return 0

        ranked = sorted(
            self._table.items(),
            key=lambda kv: sum(st.visits + st.penalty for st in kv[1].values()),
            reverse=True,
        )
        removed = len(self._table) - max_entries
        self._table = dict(ranked[:max_entries])
        return removed

    def save(self, filepath: Optional[str] = None) -> None:
        target = filepath or self.filepath
        if not target:
            return
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        serializable = {
            sk: {
                ak: {
                    "w": st.wins,
                    "l": st.losses,
                    "d": st.draws,
                    "p": round(st.penalty, 4),
                }
                for ak, st in actions.items()
            }
            for sk, actions in self._table.items()
        }
        dir_name = os.path.dirname(os.path.abspath(target))
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(serializable, f)
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def load(self, filepath: Optional[str] = None) -> None:
        target = filepath or self.filepath
        if not target or not os.path.exists(target):
            return
        with open(target, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self._table = {
            sk: {
                ak: ActionStats(
                    wins=v.get("w", 0),
                    losses=v.get("l", 0),
                    draws=v.get("d", 0),
                    penalty=v.get("p", 0.0),
                )
                for ak, v in actions.items()
            }
            for sk, actions in raw.items()
        }

    def __len__(self) -> int:
        return len(self._table)
