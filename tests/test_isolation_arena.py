"""Comprehensive unit tests for Isolation Arena rules, fog-of-war, bombs, and IsolationMasterAgent."""

from __future__ import annotations

import random

from agentwars.agents.isolation_agent import IsolationMasterAgent
from agentwars.games.isolation_arena import (
    BLAST_MASKS,
    CENTER_CELL,
    NEIGHBOR_MASKS,
    VIEW_MASKS,
    IsolationFullState,
    decode_isolation_action,
    parse_isolation_raw_state,
    rc_cell,
)


def test_initial_symmetric_setup() -> None:
    st = IsolationFullState.new_random(seed=42)
    assert st.turn == 1
    assert st.pos_a == rc_cell(4, 3)
    assert st.pos_b == rc_cell(4, 5)
    assert st.obstacles.bit_count() in (2, 4, 6)
    assert not (st.obstacles & (1 << CENTER_CELL))
    assert 3 <= st.bomb_spawn_turn <= 12
    assert st.winner is None


def test_simultaneous_collision_blocks_square_and_destroys_bomb() -> None:
    st = IsolationFullState(
        turn=5,
        pos_a=rc_cell(4, 3),
        pos_b=rc_cell(4, 5),
        bomb_spawn_turn=4,
        bomb_pickup_active=True,
    )
    st.begin_turn()
    # Both choose CENTER_CELL (4,4)
    st.step(("move", CENTER_CELL), ("move", CENTER_CELL))
    # Neither moves, centre becomes blocked trail, bomb is destroyed
    assert st.pos_a == rc_cell(4, 3)
    assert st.pos_b == rc_cell(4, 5)
    assert st.trails & (1 << CENTER_CELL)
    assert not st.bomb_pickup_active
    assert st.bomb_destroyed
    assert st.bomb_owner == 0


def test_bomb_appearance_clears_trail_and_waits_if_occupied() -> None:
    # Trail on centre is cleared when bomb spawns
    st = IsolationFullState(
        turn=4,
        pos_a=rc_cell(3, 3),
        pos_b=rc_cell(3, 5),
        trails=(1 << CENTER_CELL),
        bomb_spawn_turn=4,
    )
    st.begin_turn()
    assert st.bomb_pickup_active
    assert not (st.trails & (1 << CENTER_CELL))

    # If agent is on centre, bomb waits until unoccupied (or expires after Turn 12)
    st2 = IsolationFullState(
        turn=11,
        pos_a=CENTER_CELL,
        pos_b=rc_cell(4, 5),
        bomb_spawn_turn=11,
    )
    st2.begin_turn()
    assert not st2.bomb_pickup_active

    st2.turn = 12
    st2.begin_turn()
    assert not st2.bomb_pickup_active
    assert st2.bomb_spawn_turn == -1


def test_bomb_countdown_figure9_exact_timing() -> None:
    # Turn 8: A places bomb with countdown=3 -> Turn 11 blast after movement
    st = IsolationFullState(
        turn=8,
        pos_a=rc_cell(4, 4),
        pos_b=rc_cell(4, 6),
        bomb_owner=1,
        bomb_spawn_turn=-1,
    )
    st.begin_turn()
    st.step(("bomb", 3), ("move", rc_cell(4, 7)))
    assert st.turn == 9
    assert st.placed_bomb_cell == rc_cell(4, 4)
    assert st.placed_bomb_blast_turn == 11
    assert st.winner is None

    # Turn 9: A moves away, B moves toward blast zone (avoiding trail at 4,6)
    st.step(("move", rc_cell(3, 3)), ("move", rc_cell(3, 6)))
    assert st.turn == 10
    assert st.winner is None

    # Turn 10: A moves further away, B moves into blast zone (4,5)
    st.step(("move", rc_cell(2, 2)), ("move", rc_cell(4, 5)))
    assert st.turn == 11
    assert st.winner is None

    # Turn 11: A moves, B moves to (3,5) -> still in 3x3 blast!
    st.step(("move", rc_cell(1, 1)), ("move", rc_cell(3, 5)))
    # Blast occurs at end of Turn 11! B at (3,5) is in 3x3 of (4,4) -> A wins!
    assert st.winner == 1
    # Trails inside 3x3 are cleared
    assert not (st.trails & BLAST_MASKS[rc_cell(4, 4)])


def test_fog_of_war_visibility_5x5() -> None:
    st = IsolationFullState(
        turn=3,
        pos_a=rc_cell(0, 0),
        pos_b=rc_cell(8, 8),
        obstacles=(1 << rc_cell(7, 7)),
        trails=(1 << rc_cell(8, 7)) | (1 << rc_cell(1, 1)),
        bomb_pickup_active=True,
    )
    obs_a = st.to_observation(1)
    assert obs_a.opp_pos is None  # B at (8,8) is outside A's 5x5 view
    assert obs_a.obstacles & (1 << rc_cell(7, 7))  # Obstacles globally visible
    assert obs_a.bomb_pickup_pos == CENTER_CELL  # Bomb globally visible
    assert obs_a.visible_trails & (1 << rc_cell(1, 1))
    assert not (obs_a.visible_trails & (1 << rc_cell(8, 7)))  # Outside trail hidden


def test_decode_and_parse_raw_state() -> None:
    act = decode_isolation_action("NE", rc_cell(4, 3))
    assert act == ("move", rc_cell(3, 4))
    act_b = decode_isolation_action({"action": "bomb", "countdown": 2}, rc_cell(4, 3))
    assert act_b == ("bomb", 2)

    raw = {
        "turn": 4,
        "my_player": 1,
        "my_pos": [4, 3],
        "opp_pos": [4, 5],
        "obstacles": [[1, 1], [1, 7]],
        "trails": [[4, 2]],
        "bomb": {"pickup_active": True, "owner": 0},
    }
    parsed = parse_isolation_raw_state(raw)
    assert parsed.turn == 4
    assert parsed.pos_a == rc_cell(4, 3)
    assert parsed.pos_b == rc_cell(4, 5)
    assert parsed.bomb_pickup_active is True


def test_isolation_master_beats_random_under_fog_of_war() -> None:
    rng = random.Random(1234)
    master = IsolationMasterAgent()
    wins = 0
    draws = 0
    games = 12

    for g in range(games):
        st = IsolationFullState.new_random(seed=100 + g)
        master.reset()
        master_player = 1 if g % 2 == 0 else -1
        for _ in range(120):
            if st.winner is not None:
                break
            obs_m = st.to_observation(master_player)
            legal_m = st.legal_actions(master_player)
            act_m = master.choose_action_from_obs(obs_m, valid_actions=legal_m, time_limit=0.2)

            legal_r = st.legal_actions(-master_player)
            act_r = rng.choice(legal_r)

            if master_player == 1:
                st.step(act_m, act_r)
            else:
                st.step(act_r, act_m)

        if st.winner == master_player:
            wins += 1
        elif st.winner == 0:
            draws += 1

    assert wins >= 10, f"Expected >= 10/12 wins vs random, got {wins}W {draws}D"
