"""Fast bitboard Voronoi, endgame leaf-pruned survival capacity, and bomb-hazard evaluator."""

from __future__ import annotations

from agentwars.games.isolation_arena import (
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    IsolationArenaState,
    bitboard_dilate,
    chebyshev_dist,
)

WIN_SCORE = 1_000_000.0

# Static interiority weights for 9x9 cells (0..80)
_CELL_CENTRALITY: tuple[float, ...] = tuple(
    (4 - max(abs(idx // 9 - 4), abs(idx % 9 - 4))) * 1.0
    for idx in range(81)
)


def flood_fill_component(start_mask: int, passable_mask: int, max_steps: int = 81) -> int:
    """Return the reachable 81-bit component mask from `start_mask`."""
    visited = start_mask & passable_mask
    frontier = visited
    for _ in range(max_steps):
        nxt = bitboard_dilate(frontier) & passable_mask & ~visited
        if not nxt:
            break
        visited |= nxt
        frontier = nxt
    return visited


def flood_fill_area(start_mask: int, passable_mask: int, max_steps: int = 81) -> int:
    """Compute reachable cell count using O(steps) 81-bit integer bitboard dilation."""
    return flood_fill_component(start_mask, passable_mask, max_steps=max_steps).bit_count()


def survival_capacity(pos: int, passable_mask: int) -> tuple[int, int, int]:
    """Compute (effective_capacity, component_mask, raw_area).

    In small closed chambers (raw <= 22), dead-end leaves (degree <= 1 inside the
    component) can only be entered once at the end of a path, so excess leaves are
    subtracted. On larger open boards, raw area is preserved smoothly.
    """
    start_bit = 1 << pos
    comp = flood_fill_component(start_bit, passable_mask | start_bit)
    raw = comp.bit_count()
    if raw <= 2 or raw > 22:
        return raw, comp, raw

    leaves = 0
    m = comp & ~start_bit
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        if (NEIGHBOR_MASKS[idx] & comp).bit_count() <= 1:
            leaves += 1
        m ^= lsb

    effective = raw - max(0, leaves - 1)
    return effective, comp, raw


def voronoi_territory(
    my_start_mask: int,
    opp_start_mask: int,
    passable_mask: int,
) -> tuple[int, int, int, int]:
    """Simultaneous bitboard BFS returning (my_voronoi, opp_voronoi, my_total, opp_total)."""
    my_front = my_start_mask & passable_mask
    opp_front = opp_start_mask & passable_mask
    my_vis = my_front
    opp_vis = opp_front
    my_vor = 0
    opp_vor = 0

    for _ in range(81):
        my_next = bitboard_dilate(my_front) & passable_mask & ~my_vis
        opp_next = bitboard_dilate(opp_front) & passable_mask & ~opp_vis

        if not my_next and not opp_next:
            break

        both = my_next & opp_next
        my_only = my_next & ~opp_vis & ~both
        opp_only = opp_next & ~my_vis & ~both

        my_vor += my_only.bit_count()
        opp_vor += opp_only.bit_count()

        my_vis |= my_next
        opp_vis |= opp_next
        my_front = my_next
        opp_front = opp_next

    return my_vor, opp_vor, my_vis.bit_count(), opp_vis.bit_count()


def evaluate_isolation_state(state: IsolationArenaState, player: int) -> float:
    """Evaluate an IsolationArenaState from `player`'s perspective."""
    if state._winner is not None:
        if state._winner == player:
            return WIN_SCORE
        if state._winner == -player:
            return -WIN_SCORE
        return 0.0

    my_pos = state.pos_a if player == 1 else state.pos_b
    opp_pos = state.pos_b if player == 1 else state.pos_a

    pb_mask = (1 << state.placed_bomb_cell) if state.placed_bomb_cell >= 0 else 0
    blocked = state.obstacles | state.trails | pb_mask
    passable = ALL_CELLS_MASK & ~blocked

    my_deg1_mask = NEIGHBOR_MASKS[my_pos] & passable & ~(1 << opp_pos)
    opp_deg1_mask = NEIGHBOR_MASKS[opp_pos] & passable & ~(1 << my_pos)
    my_deg1 = my_deg1_mask.bit_count()
    opp_deg1 = opp_deg1_mask.bit_count()

    if my_deg1 == 0 and opp_deg1 == 0:
        return 0.0
    if my_deg1 == 0:
        return -WIN_SCORE * 0.95
    if opp_deg1 == 0:
        return WIN_SCORE * 0.95

    my_deg2 = (bitboard_dilate(my_deg1_mask) & passable & ~(1 << my_pos) & ~(1 << opp_pos)).bit_count()
    opp_deg2 = (bitboard_dilate(opp_deg1_mask) & passable & ~(1 << opp_pos) & ~(1 << my_pos)).bit_count()

    my_vor, opp_vor, my_area, opp_area = voronoi_territory(
        1 << my_pos,
        1 << opp_pos,
        passable | (1 << my_pos) | (1 << opp_pos),
    )

    # Disconnected endgame regime: only when components are truly small and separated
    if my_area <= 14 and opp_area <= 14 and state.bomb_owner == 0 and state.placed_bomb_cell < 0:
        my_cap, my_comp, _ = survival_capacity(my_pos, passable & ~(1 << opp_pos))
        if not (my_comp & (1 << opp_pos)) and not (NEIGHBOR_MASKS[opp_pos] & my_comp):
            opp_cap, _, _ = survival_capacity(opp_pos, passable & ~(1 << my_pos))
            score = 20.0 * (my_cap - opp_cap) + 4.0 * (my_deg1 - opp_deg1) + 1.5 * (my_deg2 - opp_deg2)
            if my_deg1 == 1:
                score -= 22.0
            if opp_deg1 == 1:
                score += 22.0
            return score

    score = 0.0
    score += 12.0 * (my_vor - opp_vor)
    score += 4.5 * (my_area - opp_area)
    score += 3.5 * (my_deg1 - opp_deg1)
    score += 1.2 * (my_deg2 - opp_deg2)
    score += 0.6 * (_CELL_CENTRALITY[my_pos] - _CELL_CENTRALITY[opp_pos])

    if my_deg1 == 1:
        score -= 20.0
    if opp_deg1 == 1:
        score += 20.0

    # Pocket entrapment penalty
    if my_area < 8 and opp_area > my_area + 4:
        score -= (10 - my_area) * 20.0
    if opp_area < 8 and my_area > opp_area + 4:
        score += (10 - opp_area) * 20.0

    # Bomb pickup race at (4,4)
    if state.bomb_pickup_active:
        my_d = chebyshev_dist(my_pos, CENTER_CELL)
        opp_d = chebyshev_dist(opp_pos, CENTER_CELL)
        score += 6.5 * (opp_d - my_d)
    else:
        score += 0.6 * (chebyshev_dist(opp_pos, CENTER_CELL) - chebyshev_dist(my_pos, CENTER_CELL))

    # Bomb ownership advantage
    if state.bomb_owner == player:
        score += 22.0
    elif state.bomb_owner == -player:
        score -= 22.0

    # Placed bomb blast hazard
    if state.placed_bomb_cell >= 0:
        bmask = BLAST_MASKS[state.placed_bomb_cell]
        in_blast_me = bool(bmask & (1 << my_pos))
        in_blast_opp = bool(bmask & (1 << opp_pos))
        if state.placed_bomb_blast_turn >= 0:
            turns_left = state.placed_bomb_blast_turn - state.turn
            if turns_left <= 0:
                if in_blast_me and not in_blast_opp:
                    return -WIN_SCORE * 0.9
                if in_blast_opp and not in_blast_me:
                    return WIN_SCORE * 0.9
            elif turns_left == 1 and in_blast_me and my_deg1 <= 1:
                score -= 85.0
        else:
            elapsed = state.turn - state.placed_bomb_placed_turn
            if elapsed >= 1:
                if in_blast_me:
                    score -= 2500.0
                if in_blast_opp:
                    score += 45.0

    return score
