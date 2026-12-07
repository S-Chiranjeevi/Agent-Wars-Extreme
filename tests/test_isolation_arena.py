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


def test_agentwars_py_wire_schema_parsing() -> None:
    raw = {
        "op": "turn",
        "matchId": "m-123",
        "you": "B",
        "t": 8,
        "pos": [4, 5],
        "opp": None,
        "oppStart": [4, 3],
        "obstacles": [[1, 1], [1, 7]],
        "trails": [[4, 6]],
        "pickup": False,
        "hasBomb": True,
        "placed": {"pos": [4, 4], "pt": 6, "cd": 3},
    }
    st = parse_isolation_raw_state(raw)
    assert st.turn == 8
    assert st.current_player() == -1
    assert st.pos_b == rc_cell(4, 5)
    assert st.pos_a == rc_cell(4, 3)
    assert st.bomb_owner == -1
    assert st.placed_bomb_cell == rc_cell(4, 4)
    assert st.placed_bomb_placed_turn == 6
    assert st.placed_bomb_blast_turn == 9


def test_play_py_official_client_lifecycle() -> None:
    from client import BoardState, EndInfo, PlacedBomb, StartInfo, TurnState
    import play

    t_state = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}
    start = StartInfo(
        match_id="match-official-1",
        resume_token="res-1",
        you="A",
        size=9,
        pos=(4, 3),
        opp_start=(4, 5),
        obstacles=[(1, 1), (1, 7)],
        turn_timeout_ms=3000,
        max_strikes=3,
    )
    m_state = play.setup_match(start, t_state)
    board = BoardState.from_start(
        size=start.size,
        you=start.you,
        pos=start.pos,
        opp_start=start.opp_start,
        obstacles=start.obstacles,
    )

    # Turn 0 -> Turn 1 belief continuity + placed bomb tile exclusion check
    placed = PlacedBomb(pos=(4, 4), pt=0, cd=None)
    board.update_from_turn(
        t=0,
        pos=(4, 3),
        opp=(4, 5),
        trails=[],
        pickup=False,
        has_bomb=False,
        placed=placed,
        strikes=0,
    )
    turn0 = TurnState(
        t=0,
        pos=(4, 3),
        opp=(4, 5),
        trails=[],
        pickup=False,
        has_bomb=False,
        placed=placed,
        strikes=0,
        deadline_ms=2500,
        board=board,
    )
    act0 = play.on_turn(turn0, m_state, t_state)
    wire0 = act0.to_wire(0)
    assert wire0["op"] == "act"
    # Must NEVER step onto placed bomb tile (4,4) (which would be dir="E")
    assert wire0.get("move") != "E"

    board.update_from_turn(
        t=1,
        pos=(3, 3),
        opp=None,
        trails=[(4, 3)],
        pickup=True,
        has_bomb=False,
        placed=None,
        strikes=0,
    )
    turn1 = TurnState(
        t=1,
        pos=(3, 3),
        opp=None,
        trails=[(4, 3)],
        pickup=True,
        has_bomb=False,
        placed=None,
        strikes=0,
        deadline_ms=2500,
        board=board,
    )
    act1 = play.on_turn(turn1, m_state, t_state)
    assert act1.to_wire(1)["op"] == "act"

    end = EndInfo(winner="A", reason="opponent_trapped", t=15, you="A")
    play.on_match_end(end, m_state, t_state)
    assert t_state["matches"] == 1
    assert t_state["wins"] == 1


def test_d4_pattern_mistake_learning_blocks_repeated_blunders(tmp_path) -> None:
    from agentwars.agents.isolation_agent import canonical_local_pattern
    from agentwars.core.memory import ExperienceMemory

    mem_path = str(tmp_path / "iso_mistakes.json")
    mem = ExperienceMemory(mem_path)
    agent = IsolationMasterAgent(memory=mem)

    # Top-right corner trap geometry around (0,7): (0,8) is corner trap, (1,7) & (1,6) are open
    obstacles = (1 << rc_cell(2, 6))
    trails = (1 << rc_cell(0, 6)) | (1 << rc_cell(1, 8))
    my_pos = rc_cell(0, 7)
    blunder_act = ("move", rc_cell(0, 8))

    p_key, p_act = canonical_local_pattern(my_pos, obstacles, trails, -1, None, blunder_act)
    # Simulate two matches where this exact final blunder led to a loss
    for _ in range(2):
        agent.on_game_end([(p_key, p_act, 1)], winner=-1, my_player=1)

    assert mem.is_known_mistake(p_key, p_act)

    # Now test a 90-degree rotated equivalent trap in bottom-right corner (7,8) -> (8,8)!
    rot_obs = (1 << rc_cell(6, 6))
    rot_trails = (1 << rc_cell(6, 8)) | (1 << rc_cell(8, 7))
    rot_pos = rc_cell(7, 8)
    rot_blunder = ("move", rc_cell(8, 8))
    rp_key, rp_act = canonical_local_pattern(rot_pos, rot_obs, rot_trails, -1, None, rot_blunder)
    assert rp_key == p_key and rp_act == p_act
    assert mem.is_known_mistake(rp_key, rp_act)

    # Ensure IsolationMasterAgent filters out the learned blunder when safe alternatives exist
    from agentwars.games.isolation_arena import IsolationArenaState
    st = IsolationArenaState(
        turn=12,
        pos_a=rot_pos,
        pos_b=rc_cell(2, 2),
        obstacles=rot_obs,
        trails=rot_trails,
        player=1,
        my_player=1,
    )
    chosen = agent.choose_action(st, valid_actions=[rot_blunder, ("move", rc_cell(7, 7))], time_limit=0.2)
    assert chosen != rot_blunder
