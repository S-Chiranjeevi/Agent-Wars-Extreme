from __future__ import annotations

import time

from agentwars.arena import run_arena
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.live_game import LiveGameState


class EvaluationView:
    """Use the same rules with either the previous or tuned heuristic."""

    def __init__(self, state, tuned: bool):
        self.state = state
        self.tuned = tuned

    def __getattr__(self, name):
        return getattr(self.state, name)

    def apply_action(self, action):
        return EvaluationView(self.state.apply_action(action), self.tuned)

    def evaluate(self, player):
        if self.tuned:
            return self.state.evaluate(player)
        winner = self.state._compute_winner()
        if winner is not None:
            return 1_000_000.0 if winner == player else (0.0 if winner == 0 else -1_000_000.0)
        score = 0.0
        rows, cols, k, board = self.state.rows, self.state.cols, self.state.win_k, self.state.board
        for row in range(rows):
            cell = board[row * cols + cols // 2]
            score += 4.0 if cell == player else (-4.0 if cell == -player else 0.0)
        for row in range(rows):
            for col in range(cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er, ec = row + (k - 1) * dr, col + (k - 1) * dc
                    if not (0 <= er < rows and 0 <= ec < cols):
                        continue
                    mine = theirs = 0
                    for step in range(k):
                        value = board[(row + step * dr) * cols + col + step * dc]
                        mine += value == player
                        theirs += value == -player
                    if mine and not theirs:
                        score += 10.0 ** (mine - 1)
                    elif theirs and not mine:
                        score -= (10.0 ** (theirs - 1)) * 1.15
        return score

    def order_actions(self, actions):
        if self.tuned:
            return self.state.order_actions(actions)
        center = (self.state.rows - 1) / 2, (self.state.cols - 1) / 2
        return sorted(actions, key=lambda a: (abs(a // self.state.cols - center[0]) + abs(a % self.state.cols - center[1])) if isinstance(a, int) and a >= 0 else 999)


class MeasuredAgent(AlphaBetaAgent):
    def __init__(self, tuned, name):
        super().__init__(name=name, max_depth=16, tt_capacity=100_000)
        self.tuned = tuned
        self.deepest_completed = 0
        self.depth_samples = []
        self.nodes_per_second = []

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        self.deepest_completed = 0
        started = time.perf_counter()
        action = super().choose_action(EvaluationView(state, self.tuned), valid_actions, time_limit)
        elapsed = time.perf_counter() - started
        if elapsed:
            self.nodes_per_second.append(self._nodes / elapsed)
            self.depth_samples.append(self.deepest_completed)
        return action

    def _search_root(self, state, actions, depth, *args, **kwargs):
        answer = super()._search_root(state, actions, depth, *args, **kwargs)
        self.deepest_completed = depth
        return answer


if __name__ == "__main__":
    tuned = MeasuredAgent(True, "Tuned")
    baseline = MeasuredAgent(False, "Baseline")
    result = run_arena(
        lambda: LiveGameState(rows=4, cols=4, win_k=3),
        tuned,
        baseline,
        num_games=20,
        time_limit=0.2,
        learn=False,
    )
    print(result)
    print("tuned score rate", (result.p1_wins + 0.5 * result.draws) / result.games)
    print("tuned completed depth samples", len(tuned.nodes_per_second))
    print("mean nodes/sec", round(sum(tuned.nodes_per_second) / max(1, len(tuned.nodes_per_second))))
    print("baseline mean nodes/sec", round(sum(baseline.nodes_per_second) / max(1, len(baseline.nodes_per_second))))
    print("tuned mean completed depth", round(sum(tuned.depth_samples) / max(1, len(tuned.depth_samples)), 2))
    print("baseline mean completed depth", round(sum(baseline.depth_samples) / max(1, len(baseline.depth_samples)), 2))
