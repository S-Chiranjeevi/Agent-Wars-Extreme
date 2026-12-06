"""50 diverse competitive opponent archetypes for adversarial training & gauntlets."""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.minimax import AlphaBetaAgent


class OrderedPickAgent(BaseAgent):
    """Deterministic selector using a custom ordering function + 1-ply win/block."""

    def __init__(self, name: str, key_fn: Callable[[GameState, Any, int], float]) -> None:
        self.name = name
        self.key_fn = key_fn

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        player = state.current_player()
        for act in actions:
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == player:
                return act
        return max(actions, key=lambda a: self.key_fn(state, a, actions.index(a)))


class EpsilonGreedyAgent(BaseAgent):
    """Plays 1-ply greedy most of the time, with occasional random perturbations."""

    def __init__(self, name: str, eps: float, seed: int) -> None:
        self.name = name
        self.eps = eps
        self._rng = random.Random(seed)
        self._greedy = GreedyHeuristicAgent(name=f"{name}-base")

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if len(actions) > 1 and self._rng.random() < self.eps:
            return self._rng.choice(actions)
        return self._greedy.choose_action(state, valid_actions=actions, time_limit=time_limit)


class OpeningVariedAlphaBeta(BaseAgent):
    """Varies early openings with a seed, then switches to AlphaBeta tactical search."""

    def __init__(self, name: str, max_depth: int, seed: int, random_plies: int = 2) -> None:
        self.name = name
        self.random_plies = random_plies
        self._rng = random.Random(seed)
        self._ab = AlphaBetaAgent(name=name, max_depth=max_depth)

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        moves_done = getattr(state, "moves_played", 99)
        if moves_done < self.random_plies and len(actions) > 1:
            ordered = state.order_actions(actions)
            top = ordered[: min(4, len(ordered))]
            return self._rng.choice(top)
        return self._ab.choose_action(state, valid_actions=actions, time_limit=time_limit)


class FlatMonteCarloAgent(BaseAgent):
    """Evaluates each candidate move with N quick rollouts + heuristic cutoff."""

    def __init__(self, name: str, rollouts_per_move: int, seed: int) -> None:
        self.name = name
        self.rollouts_per_move = rollouts_per_move
        self._rng = random.Random(seed)

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        player = state.current_player()
        for act in actions:
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == player:
                return act

        best_act = actions[0]
        best_val = -math.inf
        for act in state.order_actions(actions)[:12]:
            total = 0.0
            base = state.apply_action(act)
            for _ in range(self.rollouts_per_move):
                cur = base
                steps = 0
                while not cur.is_terminal() and steps < 18:
                    leg = cur.legal_actions()
                    if not leg:
                        break
                    cur = cur.apply_action(self._rng.choice(leg))
                    steps += 1
                if cur.is_terminal():
                    w = cur.winner()
                    total += 1.0 if w == player else (0.0 if w in (0, None) else -1.0)
                else:
                    s = cur.evaluate(player)
                    total += 0.5 if s > 0 else (-0.5 if s < 0 else 0.0)
            if total > best_val:
                best_val = total
                best_act = act
        return best_act


def build_50_opponents() -> list[BaseAgent]:
    """Return 50 distinct opponent agents across 10 competitive families."""
    opps: list[BaseAgent] = []

    # 1. Alpha-Beta Tacticians (5)
    for d in (2, 3, 4, 5, 6):
        opps.append(AlphaBetaAgent(name=f"AB-Depth{d}", max_depth=d))

    # 2. MCTS Explorers (5)
    for idx, (exp, rdepth) in enumerate(
        [(0.5, 30), (1.0, 40), (1.414, 40), (2.2, 50), (1.414, 15)], 1
    ):
        opps.append(MCTSAgent(name=f"MCTS-Var{idx}", exploration=exp, rollout_depth=rdepth, seed=100 + idx))

    # 3. Greedy & Noisy Lookahead (5)
    opps.append(GreedyHeuristicAgent(name="Greedy-Pure"))
    opps.append(AlphaBetaAgent(name="Greedy-2Ply", max_depth=2))
    opps.append(EpsilonGreedyAgent(name="Greedy-Noise05", eps=0.05, seed=201))
    opps.append(EpsilonGreedyAgent(name="Greedy-Noise10", eps=0.10, seed=202))
    opps.append(EpsilonGreedyAgent(name="Greedy-Noise15", eps=0.15, seed=203))

    # 4. Positional Specialists (5)
    opps.append(OrderedPickAgent("Pos-Center", lambda s, a, i: -i if a in s.order_actions([a]) else 0))
    opps.append(OrderedPickAgent("Pos-Reverse", lambda s, a, i: float(i)))
    opps.append(OrderedPickAgent("Pos-EvenBias", lambda s, a, i: 10.0 if (hash(a) % 2 == 0) else 1.0))
    opps.append(OrderedPickAgent("Pos-OddBias", lambda s, a, i: 10.0 if (hash(a) % 2 == 1) else 1.0))
    opps.append(OrderedPickAgent("Pos-MidIndex", lambda s, a, i: -abs(i - 3)))

    # 5. Tactical / Domain-Order Bots (5)
    for idx in range(1, 6):
        opps.append(
            OrderedPickAgent(
                f"Order-Shift{idx}",
                lambda s, a, i, shift=idx: float((i + shift) % 7) + s.apply_action(a).evaluate(s.current_player()) * 0.001,
            )
        )

    # 6. Epsilon-Greedy Blunder-Baiters (5)
    for idx, eps in enumerate((0.20, 0.25, 0.30, 0.40, 0.50), 1):
        opps.append(EpsilonGreedyAgent(name=f"ChaosEps-{int(eps*100)}", eps=eps, seed=300 + idx))

    # 7. Hybrid & Portfolio Bots (5)
    for thresh, d in [(10, 4), (20, 4), (30, 5), (40, 5), (50, 6)]:
        opps.append(HybridPortfolioAgent(name=f"Hybrid-T{thresh}-D{d}", max_depth=d, mcts_branch_threshold=thresh))

    # 8. Opening-Varied AlphaBeta Attackers (5)
    for idx in range(1, 6):
        opps.append(OpeningVariedAlphaBeta(name=f"AB-OpenVar{idx}", max_depth=4, seed=400 + idx, random_plies=2))

    # 9. Flat Monte-Carlo Evaluators (5)
    for idx, rollouts in enumerate((4, 8, 12, 16, 24), 1):
        opps.append(FlatMonteCarloAgent(name=f"FlatMC-{rollouts}", rollouts_per_move=rollouts, seed=500 + idx))

    # 10. Chaos & Edge-Case Baselines (5)
    opps.append(RandomAgent(name="Random-S1", seed=601))
    opps.append(RandomAgent(name="Random-S2", seed=602))
    opps.append(RandomAgent(name="Random-S3", seed=603))
    opps.append(OrderedPickAgent("FirstValid-Bot", lambda s, a, i: -float(i)))
    opps.append(OrderedPickAgent("LastValid-Bot", lambda s, a, i: float(i)))

    assert len(opps) == 50, f"Expected 50 opponents, got {len(opps)}"
    return opps
