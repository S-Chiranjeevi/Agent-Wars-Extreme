"""Winning Isolation Arena agent: Belief-State Tracking + Simultaneous Maximin Search."""

from __future__ import annotations

import time
from typing import Any, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    VIEW_MASKS,
    Action,
    IsolationArenaState,
    IsolationObservation,
    bitboard_dilate,
    chebyshev_dist,
)
from agentwars.games.isolation_eval import (
    WIN_SCORE,
    evaluate_isolation_state,
    flood_fill_area,
    voronoi_territory,
)
from agentwars.agents.isolation_bomb import best_bomb_countdown, should_contest_bomb_pickup


class BeliefTracker:
    """Maintains opponent position belief set & remembered trails under 5x5 fog of war."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.turn: int = 0
        self.remembered_trails: int = 0
        self.opp_belief_mask: int = 0
        self.last_seen_opp_pos: Optional[int] = None
        self.last_seen_turn: int = 0
        self.opp_has_bomb: bool = False
        self.last_placed_bomb_cell: Optional[int] = None

    def update(self, obs: IsolationObservation) -> tuple[int, int]:
        """Update belief state from current observation; return (opp_belief_mask, known_trails)."""
        # Detect bomb blast clearing trails
        if self.last_placed_bomb_cell is not None and obs.placed_bomb_cell is None:
            self.remembered_trails &= ~BLAST_MASKS[self.last_placed_bomb_cell]
            self.last_placed_bomb_cell = None
        if obs.placed_bomb_cell is not None:
            self.last_placed_bomb_cell = obs.placed_bomb_cell

        if obs.bomb_pickup_pos == CENTER_CELL:
            self.remembered_trails &= ~(1 << CENTER_CELL)

        # Update remembered trails with currently visible 5x5 window
        self.remembered_trails = (self.remembered_trails & ~obs.visible_mask) | obs.visible_trails

        passable = ALL_CELLS_MASK & ~(obs.obstacles | self.remembered_trails | (1 << obs.my_pos))
        if obs.placed_bomb_cell is not None:
            passable &= ~(1 << obs.placed_bomb_cell)

        if obs.opp_pos is not None:
            self.opp_belief_mask = 1 << obs.opp_pos
            self.last_seen_opp_pos = obs.opp_pos
            self.last_seen_turn = obs.turn
        else:
            if self.opp_belief_mask == 0 or obs.turn <= 1:
                self.opp_belief_mask = 1 << obs.opp_start_pos
            else:
                # Opponent could have moved 1 step or stayed (only if they placed a bomb)
                dilated = bitboard_dilate(self.opp_belief_mask)
                if obs.placed_bomb_cell is not None and obs.placed_bomb_placed_turn == obs.turn - 1:
                    # Opponent placed bomb last turn -> they stayed on placed_bomb_cell!
                    dilated = 1 << obs.placed_bomb_cell
                # Opponent cannot be inside our 5x5 view if opp_pos is None!
                self.opp_belief_mask = dilated & passable & ~obs.visible_mask
                if self.opp_belief_mask == 0:
                    # Fallback to any passable cell outside our view
                    self.opp_belief_mask = passable & ~obs.visible_mask

        self.turn = obs.turn
        return self.opp_belief_mask, self.remembered_trails


def _simulate_simultaneous_step(
    state: IsolationArenaState,
    my_player: int,
    my_act: Action,
    opp_act: Action,
) -> IsolationArenaState:
    """Apply simultaneous (my_act, opp_act) onto a cloned IsolationArenaState."""
    pos_a, pos_b = state.pos_a, state.pos_b
    trails = state.trails
    bomb_owner = state.bomb_owner
    bomb_pickup = state.bomb_pickup_active
    pb_cell = state.placed_bomb_cell
    pb_owner = state.placed_bomb_owner
    pb_placed = state.placed_bomb_placed_turn
    pb_blast = state.placed_bomb_blast_turn
    turn = state.turn
    winner = state._winner

    act_a = my_act if my_player == 1 else opp_act
    act_b = opp_act if my_player == 1 else my_act

    kind_a, val_a = act_a
    kind_b, val_b = act_b

    if kind_a == "move" and kind_b == "move" and val_a == val_b:
        trails |= 1 << val_a
        if bomb_pickup and val_a == CENTER_CELL:
            bomb_pickup = False
    else:
        if kind_a == "move":
            trails |= 1 << pos_a
            pos_a = val_a
            if bomb_pickup and pos_a == CENTER_CELL:
                bomb_pickup = False
                bomb_owner = 1
        if kind_b == "move":
            trails |= 1 << pos_b
            pos_b = val_b
            if bomb_pickup and pos_b == CENTER_CELL:
                bomb_pickup = False
                bomb_owner = -1

    if kind_a == "bomb":
        bomb_owner = 0
        pb_cell = pos_a
        pb_owner = 1
        pb_placed = turn
        pb_blast = turn + val_a
    if kind_b == "bomb":
        bomb_owner = 0
        pb_cell = pos_b
        pb_owner = -1
        pb_placed = turn
        pb_blast = turn + val_b

    if pb_cell >= 0 and pb_blast >= 0 and turn == pb_blast:
        bmask = BLAST_MASKS[pb_cell]
        trails &= ~bmask
        a_hit = bool(bmask & (1 << pos_a))
        b_hit = bool(bmask & (1 << pos_b))
        pb_cell = -1
        pb_owner = 0
        pb_placed = -1
        pb_blast = -1
        if a_hit and b_hit:
            winner = 0
        elif a_hit:
            winner = -1
        elif b_hit:
            winner = 1

    nxt = IsolationArenaState(
        turn=turn + 1,
        pos_a=pos_a,
        pos_b=pos_b,
        obstacles=state.obstacles,
        trails=trails,
        bomb_owner=bomb_owner,
        bomb_pickup_active=bomb_pickup,
        placed_bomb_cell=pb_cell,
        placed_bomb_owner=pb_owner,
        placed_bomb_placed_turn=pb_placed,
        placed_bomb_blast_turn=pb_blast,
        player=my_player,
        winner=winner,
        my_player=my_player,
    )
    if nxt._winner is None:
        can_a = (NEIGHBOR_MASKS[pos_a] & ~nxt._blocked_for(1)) != 0
        can_b = (NEIGHBOR_MASKS[pos_b] & ~nxt._blocked_for(-1)) != 0
        if not can_a and not can_b:
            nxt._winner = 0
        elif not can_a:
            nxt._winner = -1
        elif not can_b:
            nxt._winner = 1
    return nxt


class IsolationMasterAgent(BaseAgent):
    """Competition-grade Isolation Arena agent with Belief Tracking + Maximin Search."""

    name: str = "IsolationMaster"

    def __init__(self, name: str = "IsolationMaster") -> None:
        self.name = name
        self.belief = BeliefTracker()

    def reset(self) -> None:
        self.belief.reset()

    def choose_action_from_obs(
        self,
        obs: IsolationObservation,
        valid_actions: Optional[list[Action]] = None,
        time_limit: float = 3.4,
    ) -> Action:
        """Choose the best action directly from a fog-of-war IsolationObservation."""
        if obs.turn <= 1:
            self.belief.reset()
        opp_belief_mask, known_trails = self.belief.update(obs)

        # Pick representative opponent position (closest or most central in belief set)
        if obs.opp_pos is not None:
            rep_opp = obs.opp_pos
        else:
            # Pick cell in opp_belief_mask closest to my_pos for conservative defense
            m = opp_belief_mask
            rep_opp = obs.opp_start_pos
            best_d = 999
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                d = chebyshev_dist(obs.my_pos, idx)
                if d < best_d:
                    best_d = d
                    rep_opp = idx
                m ^= lsb

        pos_a = obs.my_pos if obs.my_player == 1 else rep_opp
        pos_b = obs.my_pos if obs.my_player == -1 else rep_opp

        pb_cell = obs.placed_bomb_cell if obs.placed_bomb_cell is not None else -1
        pb_placed = obs.placed_bomb_placed_turn if obs.placed_bomb_placed_turn is not None else -1
        pb_blast = (
            (pb_placed + obs.my_bomb_countdown)
            if (pb_cell >= 0 and pb_placed >= 0 and obs.my_bomb_countdown is not None)
            else -1
        )
        pb_owner = obs.my_player if obs.my_bomb_countdown is not None else (-obs.my_player if pb_cell >= 0 else 0)

        state = IsolationArenaState(
            turn=obs.turn,
            pos_a=pos_a,
            pos_b=pos_b,
            obstacles=obs.obstacles,
            trails=known_trails,
            bomb_owner=obs.bomb_owner,
            bomb_pickup_active=(obs.bomb_pickup_pos is not None),
            placed_bomb_cell=pb_cell,
            placed_bomb_owner=pb_owner,
            placed_bomb_placed_turn=pb_placed,
            placed_bomb_blast_turn=pb_blast,
            player=obs.my_player,
            winner=obs.winner,
            opp_belief_mask=opp_belief_mask,
            my_player=obs.my_player,
        )
        return self.choose_action(state, valid_actions=valid_actions, time_limit=time_limit)

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.4,
    ) -> Any:
        start = time.perf_counter()
        deadline = start + max(0.05, time_limit - 0.15)

        if not isinstance(state, IsolationArenaState):
            actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
            return actions[0]

        my_player = state.current_player()
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            return actions[0]

        my_pos = state.pos_a if my_player == 1 else state.pos_b
        opp_pos = state.pos_b if my_player == 1 else state.pos_a
        opp_visible = (VIEW_MASKS[my_pos] & (1 << opp_pos)) != 0 or state.turn == 1

        # 1. Bomb tactical check (escape or trap)
        bomb_actions = [a for a in actions if a[0] == "bomb"]
        move_actions = [a for a in actions if a[0] == "move"]

        best_bomb_act: Optional[Action] = None
        best_bomb_score = -1e18
        if bomb_actions:
            res = best_bomb_countdown(state, my_player)
            if res is not None:
                best_cd, b_score = res
                cand_b = ("bomb", best_cd)
                if cand_b in bomb_actions:
                    best_bomb_act = cand_b
                    best_bomb_score = b_score

        if not move_actions:
            return best_bomb_act if best_bomb_act is not None else actions[0]

        # 2. Simultaneous Maximin Search when opponent is visible (or close)
        opp_moves_mask = NEIGHBOR_MASKS[opp_pos] & ~state._blocked_for(-my_player)
        opp_actions: list[Action] = []
        m = opp_moves_mask
        while m:
            lsb = m & -m
            opp_actions.append(("move", lsb.bit_length() - 1))
            m ^= lsb
        if not opp_actions:
            return move_actions[0]

        ordered_my = state.order_actions(move_actions)
        best_action: Action = ordered_my[0]
        best_value = -1e18

        contest_pickup = should_contest_bomb_pickup(state, my_player)

        for my_act in ordered_my:
            if time.perf_counter() >= deadline:
                break

            if opp_visible:
                # Full simultaneous matrix row evaluation
                worst = 1e18
                total = 0.0
                for opp_act in opp_actions:
                    nxt = _simulate_simultaneous_step(state, my_player, my_act, opp_act)
                    val = self._search_2ply(nxt, my_player, deadline)
                    if val < worst:
                        worst = val
                    total += val
                avg = total / len(opp_actions)
                row_score = 0.72 * worst + 0.28 * avg
            else:
                # Fog-of-war: evaluate Voronoi against belief mask + self-area safety
                row_score = self._eval_fog_move(state, my_player, my_act[1])

            if contest_pickup and my_act[1] == CENTER_CELL:
                row_score += 25.0

            if row_score > best_value:
                best_value = row_score
                best_action = my_act

        # Compare best move against tactical bomb placement
        if best_bomb_act is not None and best_bomb_score > 40.0 and best_value < 80.0:
            return best_bomb_act

        return best_action

    def _eval_fog_move(self, state: IsolationArenaState, my_player: int, target: int) -> float:
        my_pos = state.pos_a if my_player == 1 else state.pos_b
        pb_mask = (1 << state.placed_bomb_cell) if state.placed_bomb_cell >= 0 else 0
        new_trails = state.trails | (1 << my_pos)
        passable = ALL_CELLS_MASK & ~(state.obstacles | new_trails | pb_mask)
        opp_belief = state.opp_belief_mask & passable
        if not opp_belief:
            opp_belief = 1 << (state.pos_b if my_player == 1 else state.pos_a)

        my_vor, opp_vor, my_area, _ = voronoi_territory(
            1 << target, opp_belief, passable | opp_belief
        )
        deg1_mask = NEIGHBOR_MASKS[target] & passable
        deg1 = deg1_mask.bit_count()
        if deg1 == 0:
            return -WIN_SCORE * 0.95

        # 2-ply self-area & mobility check to avoid stepping into narrowing dead-end pockets
        best_next_area = 0
        best_next_deg = 0
        passable2 = passable & ~(1 << target)
        m = deg1_mask
        while m:
            lsb = m & -m
            nxt = lsb.bit_length() - 1
            m ^= lsb
            d2 = (NEIGHBOR_MASKS[nxt] & passable2).bit_count()
            if d2 > best_next_deg:
                best_next_deg = d2
            a2 = flood_fill_area(1 << nxt, passable2 | (1 << nxt), max_steps=20)
            if a2 > best_next_area:
                best_next_area = a2

        score = (
            12.0 * (my_vor - opp_vor)
            + 5.0 * my_area
            + 4.0 * best_next_area
            + 4.5 * deg1
            + 2.5 * best_next_deg
        )
        if deg1 == 1:
            score -= 35.0
        elif deg1 == 2:
            score -= 6.0
        if best_next_deg == 0:
            score -= 120.0

        # Avoid opponent placed bomb blast zone
        if state.placed_bomb_cell >= 0 and state.placed_bomb_blast_turn < 0:
            if (state.turn - state.placed_bomb_placed_turn) >= 1 and (
                BLAST_MASKS[state.placed_bomb_cell] & (1 << target)
            ):
                score -= 150.0
        return score

    def _search_2ply(self, state: IsolationArenaState, my_player: int, deadline: float) -> float:
        """2-to-4 ply minimax lookahead after simultaneous resolution."""
        if state._winner is not None:
            return evaluate_isolation_state(state, my_player)
        if time.perf_counter() >= deadline:
            return evaluate_isolation_state(state, my_player)

        base_eval = evaluate_isolation_state(state, my_player)
        if abs(base_eval) >= WIN_SCORE * 0.5:
            return base_eval

        my_pos = state.pos_a if my_player == 1 else state.pos_b
        opp_pos = state.pos_b if my_player == 1 else state.pos_a
        my_next_mask = NEIGHBOR_MASKS[my_pos] & ~state._blocked_for(my_player)
        if not my_next_mask:
            return -WIN_SCORE * 0.95

        opp_next_mask = NEIGHBOR_MASKS[opp_pos] & ~state._blocked_for(-my_player)
        opp_cands: list[int] = []
        om = opp_next_mask
        while om and len(opp_cands) < 3:
            lsb = om & -om
            opp_cands.append(lsb.bit_length() - 1)
            om ^= lsb
        if not opp_cands:
            return WIN_SCORE * 0.95

        # Order top 4 my_next moves by immediate degree + center
        my_cands: list[int] = []
        mm = my_next_mask
        while mm:
            lsb = mm & -mm
            my_cands.append(lsb.bit_length() - 1)
            mm ^= lsb
        my_cands.sort(
            key=lambda c: (NEIGHBOR_MASKS[c] & ~state._blocked_for(my_player)).bit_count(),
            reverse=True,
        )

        best_follow = -1e18
        for mc in my_cands[:4]:
            if time.perf_counter() >= deadline:
                break
            worst_opp = 1e18
            for oc in opp_cands:
                nxt = _simulate_simultaneous_step(state, my_player, ("move", mc), ("move", oc))
                val = evaluate_isolation_state(nxt, my_player)
                if val < worst_opp:
                    worst_opp = val
            if worst_opp > best_follow:
                best_follow = worst_opp

        return 0.35 * base_eval + 0.65 * best_follow if best_follow > -1e17 else base_eval
