"""Ultra-fast inlined bitboard Voronoi, portal/chokepoint detection, and survival evaluator."""

from __future__ import annotations

from agentwars.games.isolation_arena import (
    _CHEB_TABLE,
    ALL_CELLS_MASK,
    BLAST_MASKS,
    CENTER_CELL,
    COLS,
    NEIGHBOR_MASKS,
    NOT_COL_0,
    NOT_COL_8,
    IsolationArenaState,
)

WIN_SCORE = 1_000_000.0

# Static interiority weights for 9x9 cells (0..80)
_CELL_CENTRALITY: tuple[float, ...] = tuple(
    (4 - max(abs(idx // 9 - 4), abs(idx % 9 - 4))) * 1.0
    for idx in range(81)
)


def flood_fill_component(start_mask: int, passable_mask: int, max_steps: int = 81) -> int:
    """Return the reachable 81-bit component mask from `start_mask` with inlined bit dilation."""
    visited = start_mask & passable_mask
    frontier = visited
    not_c0 = NOT_COL_0
    not_c8 = NOT_COL_8
    all_m = ALL_CELLS_MASK
    for _ in range(max_steps):
        horiz = frontier | ((frontier & not_c0) >> 1) | ((frontier & not_c8) << 1)
        nxt = (horiz | (horiz >> COLS) | ((horiz << COLS) & all_m)) & passable_mask & ~visited
        if not nxt:
            break
        visited |= nxt
        frontier = nxt
    return visited


def flood_fill_area(start_mask: int, passable_mask: int, max_steps: int = 81) -> int:
    """Compute reachable cell count using O(steps) 81-bit integer bitboard dilation."""
    return flood_fill_component(start_mask, passable_mask, max_steps=max_steps).bit_count()


def survival_capacity(pos: int, passable_mask: int) -> tuple[int, int, int]:
    """Compute (effective_capacity, component_mask, raw_area) with closed-chamber leaf pruning."""
    start_bit = 1 << pos
    comp = flood_fill_component(start_bit, passable_mask | start_bit)
    raw = comp.bit_count()
    if raw <= 2 or raw > 22:
        return raw, comp, raw

    leaves = 0
    m = comp & ~start_bit
    nmasks = NEIGHBOR_MASKS
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        if (nmasks[idx] & comp).bit_count() <= 1:
            leaves += 1
        m ^= lsb

    effective = raw - max(0, leaves - 1)
    return effective, comp, raw


def voronoi_territory(
    my_start_mask: int,
    opp_start_mask: int,
    passable_mask: int,
) -> tuple[int, int, int, int]:
    """Inlined simultaneous bitboard BFS returning (my_voronoi, opp_voronoi, my_total, opp_total)."""
    my_front = my_start_mask & passable_mask
    opp_front = opp_start_mask & passable_mask
    my_vis = my_front
    opp_vis = opp_front
    my_vor = 0
    opp_vor = 0

    not_c0 = NOT_COL_0
    not_c8 = NOT_COL_8
    all_m = ALL_CELLS_MASK

    while my_front or opp_front:
        if my_front:
            mh = my_front | ((my_front & not_c0) >> 1) | ((my_front & not_c8) << 1)
            my_next = (mh | (mh >> COLS) | ((mh << COLS) & all_m)) & passable_mask & ~my_vis
        else:
            my_next = 0

        if opp_front:
            oh = opp_front | ((opp_front & not_c0) >> 1) | ((opp_front & not_c8) << 1)
            opp_next = (oh | (oh >> COLS) | ((oh << COLS) & all_m)) & passable_mask & ~opp_vis
        else:
            opp_next = 0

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


def _is_portal_cell(pos: int, deg_mask: int) -> bool:
    """Detect 1-square NavMesh portal: degree-2 cell whose 2 exits are non-adjacent."""
    lsb1 = deg_mask & -deg_mask
    rest = deg_mask ^ lsb1
    if not rest:
        return False
    idx1 = lsb1.bit_length() - 1
    return not (NEIGHBOR_MASKS[idx1] & rest)


def evaluate_raw_state(
    pos_a: int,
    pos_b: int,
    obstacles: int,
    trails: int,
    bomb_owner: int,
    bomb_pickup_active: bool,
    placed_bomb_cell: int,
    placed_bomb_placed_turn: int,
    placed_bomb_blast_turn: int,
    turn: int,
    winner: int | None,
    player: int,
    vor_scale: float = 12.0,
) -> float:
    """Zero-allocation evaluation directly on primitive bitboard ints."""
    if winner is not None:
        if winner == player:
            return WIN_SCORE
        if winner == -player:
            return -WIN_SCORE
        return 0.0

    my_pos = pos_a if player == 1 else pos_b
    opp_pos = pos_b if player == 1 else pos_a

    pb_mask = (1 << placed_bomb_cell) if placed_bomb_cell >= 0 else 0
    blocked = obstacles | trails | pb_mask
    passable = ALL_CELLS_MASK & ~blocked

    nmasks = NEIGHBOR_MASKS
    my_bit = 1 << my_pos
    opp_bit = 1 << opp_pos
    my_deg1_mask = nmasks[my_pos] & passable & ~opp_bit
    opp_deg1_mask = nmasks[opp_pos] & passable & ~my_bit
    my_deg1 = my_deg1_mask.bit_count()
    opp_deg1 = opp_deg1_mask.bit_count()

    if my_deg1 == 0 and opp_deg1 == 0:
        return 0.0
    if my_deg1 == 0:
        return -WIN_SCORE * 0.95
    if opp_deg1 == 0:
        return WIN_SCORE * 0.95

    # Inlined 2-step dilation for deg2
    pass_no_pos = passable & ~my_bit & ~opp_bit
    mh = my_deg1_mask | ((my_deg1_mask & NOT_COL_0) >> 1) | ((my_deg1_mask & NOT_COL_8) << 1)
    my_deg2 = ((mh | (mh >> COLS) | ((mh << COLS) & ALL_CELLS_MASK)) & pass_no_pos).bit_count()
    oh = opp_deg1_mask | ((opp_deg1_mask & NOT_COL_0) >> 1) | ((opp_deg1_mask & NOT_COL_8) << 1)
    opp_deg2 = ((oh | (oh >> COLS) | ((oh << COLS) & ALL_CELLS_MASK)) & pass_no_pos).bit_count()

    my_vor, opp_vor, my_area, opp_area = voronoi_territory(
        my_bit,
        opp_bit,
        passable | my_bit | opp_bit,
    )

    # Disconnected endgame regime
    if my_area <= 14 and opp_area <= 14 and bomb_owner == 0 and placed_bomb_cell < 0:
        my_cap, my_comp, _ = survival_capacity(my_pos, passable & ~opp_bit)
        if not (my_comp & opp_bit) and not (nmasks[opp_pos] & my_comp):
            opp_cap, _, _ = survival_capacity(opp_pos, passable & ~my_bit)
            score = 20.0 * (my_cap - opp_cap) + 4.0 * (my_deg1 - opp_deg1) + 1.5 * (my_deg2 - opp_deg2)
            if my_deg1 == 1:
                score -= 22.0
            if opp_deg1 == 1:
                score += 22.0
            return score

    score = (
        vor_scale * (my_vor - opp_vor)
        + 4.5 * (my_area - opp_area)
        + 3.5 * (my_deg1 - opp_deg1)
        + 1.2 * (my_deg2 - opp_deg2)
        + 0.6 * (_CELL_CENTRALITY[my_pos] - _CELL_CENTRALITY[opp_pos])
    )

    if my_deg1 == 1:
        score -= 22.0
    elif my_deg1 == 2 and _is_portal_cell(my_pos, my_deg1_mask):
        # Stepping into a 1-wide NavMesh portal near opponent risks immediate cutoff
        if _CHEB_TABLE[my_pos * 81 + opp_pos] <= 3:
            score -= 10.0
    if opp_deg1 == 1:
        score += 20.0

    # Pocket entrapment penalty
    if my_area < 8 and opp_area > my_area + 4:
        score -= (10 - my_area) * 20.0
    if opp_area < 8 and my_area > opp_area + 4:
        score += (10 - opp_area) * 20.0

    # Bomb pickup race at (4,4)
    if bomb_pickup_active:
        my_d = _CHEB_TABLE[my_pos * 81 + CENTER_CELL]
        opp_d = _CHEB_TABLE[opp_pos * 81 + CENTER_CELL]
        score += 6.5 * (opp_d - my_d)
    else:
        score += 0.6 * (
            _CHEB_TABLE[opp_pos * 81 + CENTER_CELL] - _CHEB_TABLE[my_pos * 81 + CENTER_CELL]
        )

    # Bomb ownership advantage
    if bomb_owner == player:
        score += 22.0
    elif bomb_owner == -player:
        score -= 22.0

    # Placed bomb blast hazard
    if placed_bomb_cell >= 0:
        bmask = BLAST_MASKS[placed_bomb_cell]
        in_blast_me = bool(bmask & my_bit)
        in_blast_opp = bool(bmask & opp_bit)
        if placed_bomb_blast_turn >= 0:
            turns_left = placed_bomb_blast_turn - turn
            if turns_left <= 0:
                if in_blast_me and not in_blast_opp:
                    return -WIN_SCORE * 0.9
                if in_blast_opp and not in_blast_me:
                    return WIN_SCORE * 0.9
            elif turns_left == 1 and in_blast_me and my_deg1 <= 1:
                score -= 85.0
        else:
            elapsed = turn - placed_bomb_placed_turn
            if elapsed >= 1:
                if in_blast_me:
                    score -= 2500.0
                if in_blast_opp:
                    score += 45.0

    return score


def evaluate_isolation_state(state: IsolationArenaState, player: int) -> float:
    """Evaluate an IsolationArenaState from `player`'s perspective."""
    return evaluate_raw_state(
        pos_a=state.pos_a,
        pos_b=state.pos_b,
        obstacles=state.obstacles,
        trails=state.trails,
        bomb_owner=state.bomb_owner,
        bomb_pickup_active=state.bomb_pickup_active,
        placed_bomb_cell=state.placed_bomb_cell,
        placed_bomb_placed_turn=state.placed_bomb_placed_turn,
        placed_bomb_blast_turn=state.placed_bomb_blast_turn,
        turn=state.turn,
        winner=state._winner,
        player=player,
    )
