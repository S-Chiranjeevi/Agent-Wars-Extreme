"""Bomb tactics module for Isolation Arena: pickup, offensive trap, defensive escape."""

from __future__ import annotations

from typing import Optional

from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    BOMB_COUNTDOWNS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    IsolationArenaState,
    chebyshev_dist,
)
from agentwars.games.isolation_eval import flood_fill_area


def can_escape_own_bomb(
    my_pos: int,
    obstacles: int,
    trails: int,
    opp_pos: int,
    countdown: int,
) -> bool:
    """Verify at least one safe escape path outside BLAST_MASKS[my_pos] within `countdown` turns."""
    blast = BLAST_MASKS[my_pos]
    passable = ALL_CELLS_MASK & ~(obstacles | trails | (1 << my_pos))
    # We must step out on turn+1..turn+countdown; on blast turn we cannot be in `blast`
    # Check 2-step or `countdown`-step reachability to a cell outside `blast`
    frontier = 1 << my_pos
    visited = frontier
    for step in range(1, countdown + 1):
        # Expand 1 step (avoiding placed bomb square my_pos and obstacles/trails)
        nxt = 0
        m = frontier
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            nxt |= NEIGHBOR_MASKS[idx]
            m ^= lsb
        nxt &= passable & ~(1 << opp_pos if step == 1 else 0) & ~visited
        if not nxt:
            return False
        visited |= nxt
        frontier = nxt
        if step == countdown and (frontier & ~blast):
            return True
    # Also valid if we reached outside `blast` earlier and still have a safe move outside `blast`
    safe_reached = visited & ~blast
    return safe_reached != 0


def evaluate_bomb_placement(
    state: IsolationArenaState,
    player: int,
    countdown: int,
) -> float:
    """Score placing the bomb at `my_pos` with `countdown` in {2, 3, 4, 5}."""
    my_pos = state.pos_a if player == 1 else state.pos_b
    opp_pos = state.pos_b if player == 1 else state.pos_a

    if not can_escape_own_bomb(my_pos, state.obstacles, state.trails, opp_pos, countdown):
        return -500_000.0

    blast = BLAST_MASKS[my_pos]
    passable_now = ALL_CELLS_MASK & ~(state.obstacles | state.trails)
    area_now = flood_fill_area(1 << my_pos, passable_now)
    area_after = flood_fill_area(1 << my_pos, (passable_now | (blast & ~state.obstacles)))

    score = -25.0  # Base opportunity cost of spending the one-time bomb & losing a tempo move

    # 1. Defensive wall-break: we are trapped in a small pocket and bomb opens significant territory
    if area_now <= 10 and area_after >= area_now + 6:
        score += 120.0 + (area_after - area_now) * 8.0
        # Prefer shorter countdown (2 or 3) when escaping a tight pocket
        score += (6 - countdown) * 10.0

    # 2. Offensive trap: opponent is inside or adjacent to blast zone with low mobility
    opp_dist = chebyshev_dist(my_pos, opp_pos)
    if opp_dist <= 1:
        score += 55.0
        if countdown == 2:
            score += 25.0
    elif opp_dist == 2:
        opp_mob = (NEIGHBOR_MASKS[opp_pos] & passable_now & ~(1 << my_pos)).bit_count()
        if opp_mob <= 3:
            score += 35.0

    return score


def best_bomb_countdown(state: IsolationArenaState, player: int) -> Optional[tuple[int, float]]:
    """Return (best_countdown, score) if placing a bomb is legal, else None."""
    if state.bomb_owner != player or state.placed_bomb_cell >= 0:
        return None
    best_cd = 3
    best_score = -1e18
    for cd in BOMB_COUNTDOWNS:
        s = evaluate_bomb_placement(state, player, cd)
        if s > best_score:
            best_score = s
            best_cd = cd
    return best_cd, best_score


def should_contest_bomb_pickup(state: IsolationArenaState, player: int) -> bool:
    """Return True if racing for the bomb pickup at (4,4) is favourable."""
    if not state.bomb_pickup_active:
        return False
    my_pos = state.pos_a if player == 1 else state.pos_b
    opp_pos = state.pos_b if player == 1 else state.pos_a
    my_d = chebyshev_dist(my_pos, CENTER_CELL)
    opp_d = chebyshev_dist(opp_pos, CENTER_CELL)
    # Contest if we are closer, or equidistant when we can afford a collision
    return my_d <= opp_d
