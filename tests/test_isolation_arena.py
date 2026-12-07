"""Comprehensive unit tests for Isolation Arena rules, fog-of-war, bombs, and IsolationMasterAgent."""

from __future__ import annotations

import random
import time
from pathlib import Path

import pytest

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
from agentwars.sdk_adapter import CompetitionRunner
from agentwars.agents.isolation_bomb import counter_bomb_safe_moves, evaluate_bomb_placement
from agentwars.games.isolation_eval import survival_capacity


def test_initial_symmetric_setup() -> None:
    st = IsolationFullState.new_random(seed=42)
    assert st.turn == 1
    assert st.pos_a == rc_cell(4, 3)
    assert st.pos_b == rc_cell(4, 5)
    assert st.obstacles.bit_count() in (2, 4, 6)
    assert not (st.obstacles & (1 << CENTER_CELL))
    assert 3 <= st.bomb_spawn_turn <= 12
    assert st.winner is None


def test_tree_chamber_capacity_follows_longest_single_branch() -> None:
    # A five-cell corridor split at the center offers only three cells of
    # survival from the middle; the two leaves cannot both be visited.
    corridor = sum(1 << rc_cell(4, c) for c in range(2, 7))
    middle_capacity, middle_component, middle_area = survival_capacity(rc_cell(4, 4), corridor)
    end_capacity, _, _ = survival_capacity(rc_cell(4, 2), corridor)

    assert middle_component == corridor
    assert middle_area == 5
    assert middle_capacity == 3
    assert end_capacity == 5


def test_large_chamber_capacity_accounts_for_dead_end_leaves() -> None:
    # The 5x5 core is cyclic, while the two diagonal fringe cells are leaves
    # under the game's 8-directional movement. Only one can be the final cell
    # of a non-repeating route from the core.
    core = sum(1 << rc_cell(r, c) for r in range(2, 7) for c in range(2, 7))
    leaves = (1 << rc_cell(1, 1)) | (1 << rc_cell(1, 7))
    chamber = core | leaves

    capacity, component, raw_area = survival_capacity(rc_cell(4, 4), chamber)

    assert component == chamber
    assert raw_area == 27
    assert capacity == 26


def test_capacity_uses_only_the_larger_side_of_a_large_articulation() -> None:
    # The center is a one-cell cut joining two cyclic 16-cell branches. Once
    # the player leaves it, the trail blocks return, so the two branches cannot
    # be combined into one survival route.
    left = sum(1 << rc_cell(r, c) for r in range(2, 7) for c in range(3))
    left |= 1 << rc_cell(4, 3)
    right = sum(1 << rc_cell(r, c) for r in range(2, 7) for c in range(6, 9))
    right |= 1 << rc_cell(4, 5)
    chamber = left | right | (1 << rc_cell(4, 4))

    capacity, component, raw_area = survival_capacity(rc_cell(4, 4), chamber)

    assert component == chamber
    assert raw_area == 33
    assert capacity == 17


def test_fog_survival_2ply_keeps_per_start_capacity_after_a_loop_breaks() -> None:
    # Removing the center of this loop leaves one tree component. The two
    # candidate starts share that component, but the east start reaches the
    # distant branch and has one more safe turn than the west start.
    from agentwars.agents.isolation_agent import IsolationMasterAgent
    from agentwars.games.isolation_eval import survival_capacity

    pos = rc_cell(4, 4)
    cells = (
        rc_cell(5, 2), rc_cell(4, 3), rc_cell(4, 5),
        rc_cell(3, 2), rc_cell(2, 1), rc_cell(1, 2),
        rc_cell(1, 3), rc_cell(1, 4), rc_cell(1, 5),
        rc_cell(1, 6), rc_cell(2, 7), rc_cell(3, 6),
    )
    passable = sum(1 << cell for cell in cells)
    agent = IsolationMasterAgent()

    actual = agent._fog_survival_2ply(pos, passable)
    pass2 = passable & ~(1 << pos)
    expected_cap = max(
        survival_capacity(cell, pass2)[0]
        for cell in (rc_cell(4, 3), rc_cell(4, 5))
    )

    assert expected_cap == 12
    assert actual == (expected_cap, 2, 0)


def test_bomb_trap_verifies_all_simple_paths_before_declaring_forced_kill() -> None:
    # A is able to leave the 3x3 blast in two moves, while B is walled into a
    # zero-mobility pocket inside it.  This verifies the exact path test rather
    # than a coarse component/BFS estimate.
    open_cells = {rc_cell(4, 4), rc_cell(4, 3), rc_cell(5, 2), rc_cell(6, 1), rc_cell(3, 5)}
    obstacles = sum(1 << cell for cell in range(81) if cell not in open_cells)
    state = __import__("agentwars.games.isolation_arena", fromlist=["IsolationArenaState"]).IsolationArenaState(
        turn=8, pos_a=rc_cell(4, 4), pos_b=rc_cell(3, 5), obstacles=obstacles,
        bomb_owner=1, player=1,
    )
    assert evaluate_bomb_placement(state, 1, 2) >= 400_000.0


def test_counter_bomb_safe_moves_uses_earliest_unknown_countdown() -> None:
    from agentwars.games.isolation_arena import IsolationArenaState

    state = IsolationArenaState(
        turn=11, pos_a=rc_cell(3, 4), pos_b=rc_cell(5, 5),
        placed_bomb_cell=CENTER_CELL, placed_bomb_owner=-1,
        placed_bomb_placed_turn=10, placed_bomb_blast_turn=-1, player=1,
    )
    safe = counter_bomb_safe_moves(state, 1)
    # (2,3) is immediately outside the centre blast and has a continuation.
    assert safe & (1 << rc_cell(2, 3))
    # The placed-bomb square is never a legal escape move.
    assert not (safe & (1 << CENTER_CELL))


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


def test_raw_state_and_action_parsers_reject_malformed_scalars_safely() -> None:
    with pytest.raises(ValueError, match="turn"):
        parse_isolation_raw_state({"turn": "not-a-number"})
    with pytest.raises(ValueError, match="player id"):
        parse_isolation_raw_state({"my_player": False})
    with pytest.raises(ValueError, match="position"):
        parse_isolation_raw_state({"my_pos": {"row": "invalid", "col": 3}})
    with pytest.raises(ValueError, match="non-negative"):
        parse_isolation_raw_state({"my_pos": [4, 3], "obstacles": -1})

    parsed = parse_isolation_raw_state(
        {
            "turn": 3,
            "my_pos": [4, 3],
            "pickup": "false",
            "has_bomb": "false",
            "placed": {"pos": [3, 3], "pt": 2, "cd": "invalid"},
        }
    )
    assert parsed.bomb_pickup_active is False
    assert parsed.bomb_owner == 0
    assert parsed.placed_bomb_blast_turn == -1

    with pytest.raises(ValueError, match="countdown"):
        decode_isolation_action({"action": "bomb", "countdown": "invalid"}, rc_cell(4, 3))
    with pytest.raises(ValueError):
        decode_isolation_action(("move", True), rc_cell(4, 3))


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


@pytest.mark.parametrize("mistake_kind", ["exact", "local-pattern"])
def test_learned_fatal_bomb_mistake_is_filtered_before_tactical_selection(mistake_kind: str) -> None:
    from agentwars.agents.isolation_agent import canonical_local_pattern
    from agentwars.core.memory import ExperienceMemory
    from agentwars.games.isolation_arena import IsolationArenaState

    my_pos = rc_cell(4, 4)
    opp_pos = rc_cell(4, 6)
    state = IsolationArenaState(
        turn=13,
        pos_a=my_pos,
        pos_b=opp_pos,
        bomb_owner=1,
        player=1,
        my_player=1,
    )
    memory = ExperienceMemory()
    bomb_action = ("bomb", 3)

    if mistake_kind == "exact":
        # One terminal loss gives this exact action a high enough penalty to
        # classify it as a known mistake.
        memory.record_game([(state.state_key(), bomb_action, 1)], winner=-1, my_player=1)
    else:
        # Model a bomb choice immediately before the final forced move. Its
        # penalty is above the known-mistake threshold, and the pattern is
        # shared even though the exact state has since advanced a turn.
        p_key, p_act = canonical_local_pattern(
            my_pos, state.obstacles, state.trails, state.placed_bomb_cell, opp_pos, bomb_action
        )
        history = [(('prior', i), ("move", i), 1) for i in range(9)]
        history.extend([(p_key, p_act, 1), (("final",), ("move", 0), 1)])
        memory.record_game(history, winner=-1, my_player=1)
        assert memory.is_known_mistake(p_key, p_act)

    agent = IsolationMasterAgent(memory=memory)
    chosen = agent.choose_action(
        state,
        valid_actions=[bomb_action, ("move", rc_cell(3, 4))],
        time_limit=0.2,
    )

    assert chosen != bomb_action


def test_single_fatal_local_move_pattern_is_filtered_on_revisit() -> None:
    from agentwars.agents.isolation_agent import canonical_local_pattern
    from agentwars.core.memory import ExperienceMemory
    from agentwars.games.isolation_arena import IsolationArenaState

    my_pos = rc_cell(4, 4)
    opp_pos = rc_cell(4, 6)
    bad_move = ("move", rc_cell(3, 4))
    safe_move = ("move", rc_cell(4, 3))
    memory = ExperienceMemory()

    p_key, p_act = canonical_local_pattern(my_pos, 0, 0, -1, opp_pos, bad_move)
    memory.record_game([(p_key, p_act, 1)], winner=-1, my_player=1)
    assert memory.is_known_mistake(p_key, p_act)

    state = IsolationArenaState(
        turn=13,
        pos_a=my_pos,
        pos_b=opp_pos,
        player=1,
        my_player=1,
    )
    current_key, current_action = canonical_local_pattern(
        my_pos, state.obstacles, state.trails, state.placed_bomb_cell, opp_pos, bad_move
    )
    assert (current_key, current_action) == (p_key, p_act)

    agent = IsolationMasterAgent(memory=memory, max_depth=2)
    agent._search_simultaneous_root = lambda _state, _player, actions, *_args: (
        bad_move if bad_move in actions else actions[0],
        0.0,
    )
    chosen = agent.choose_action(
        state,
        valid_actions=[bad_move, safe_move],
        time_limit=0.2,
    )

    assert chosen == safe_move


def test_latency_p99_under_3_45s_and_zero_illegal_moves(tmp_path: Path) -> None:
    from scripts.benchmark_isolation import obs_to_raw_state, voronoi_1ply_bot

    master = IsolationMasterAgent()
    runner = CompetitionRunner(
        parser=parse_isolation_raw_state,
        agent=IsolationMasterAgent(),
        memory_path=str(tmp_path / "mem.json"),
        time_limit=3.4,
        hard_timeout_slack=0.35,
        match_log_dir=None,
    )
    latencies_ms: list[float] = []
    try:
        for g in range(6):
            st = IsolationFullState.new_random(seed=700 + g)
            rng = random.Random(700 + g)
            master_player = 1 if g % 2 == 0 else -1
            use_runner = g >= 4
            mid = f"ci-lat-{g}"
            if use_runner:
                runner.reset_match(my_player=master_player, match_id=mid)
            else:
                master.reset()

            for _ in range(120):
                if st.winner is not None:
                    break
                st.begin_turn()
                obs_m = st.to_observation(master_player)
                legal_m = st.legal_actions(master_player)
                t0 = time.perf_counter()
                if use_runner:
                    act_m = runner.play(obs_to_raw_state(obs_m), valid_actions=legal_m, match_id=mid)
                else:
                    act_m = master.choose_action_from_obs(obs_m, valid_actions=legal_m, time_limit=3.4)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert act_m in legal_m, f"Illegal move {act_m} not in {legal_m}"

                obs_opp = st.to_observation(-master_player)
                legal_opp = st.legal_actions(-master_player)
                act_opp = voronoi_1ply_bot(obs_opp, legal_opp, rng)
                if master_player == 1:
                    st.step(act_m, act_opp)
                else:
                    st.step(act_opp, act_m)
    finally:
        runner.close()

    assert latencies_ms
    latencies_ms.sort()
    p99_ms = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.99))]
    assert p99_ms < 3450.0, f"p99 latency {p99_ms:.2f}ms exceeded 3450ms"
    assert latencies_ms[-1] < 3450.0, f"Max latency {latencies_ms[-1]:.2f}ms exceeded 3450ms"


def test_malformed_raw_state_payloads_never_crash(tmp_path: Path) -> None:
    runner = CompetitionRunner(
        parser=parse_isolation_raw_state,
        agent=IsolationMasterAgent(),
        memory_path=str(tmp_path / "malformed.json"),
        time_limit=0.25,
        match_log_dir=None,
    )
    valid = ["N", "NE", "S"]
    payloads = [
        None,
        "corrupt-payload",
        12345,
        {},
        {"turn": "bad-int", "my_pos": "nope"},
        {"turn": 3, "my_player": "A", "my_pos": [-9, 99], "opp_pos": [99, -1], "obstacles": "bad"},
        {"turn": 5, "my_pos": [4, 3], "trails": [None, [1], ["x", "y"]], "bomb": "invalid"},
        {"t": 2, "pos": [4, 3], "opp": None, "trails": None, "obstacles": None, "placed": "oops"},
    ]
    try:
        runner.reset_match(my_player=1, match_id="malformed-ci")
        for idx, payload in enumerate(payloads):
            act = runner.play(payload, valid_actions=valid, match_id=f"malformed-ci-{idx}")
            assert act in valid, f"Payload {idx} returned invalid action {act}"
    finally:
        runner.close()


def test_standard_gauntlet_win_rate_at_least_90_percent() -> None:
    from scripts.benchmark_isolation import random_bot

    master = IsolationMasterAgent()
    wins = 0
    games = 20
    for g in range(games):
        st = IsolationFullState.new_random(seed=1500 + g)
        rng = random.Random(2500 + g)
        master.reset()
        master_player = 1 if g % 2 == 0 else -1
        for _ in range(140):
            if st.winner is not None:
                break
            st.begin_turn()
            obs_m = st.to_observation(master_player)
            legal_m = st.legal_actions(master_player)
            # This is a strength check, not the separate latency test below;
            # give search enough budget to avoid CI scheduling noise.
            act_m = master.choose_action_from_obs(obs_m, valid_actions=legal_m, time_limit=0.25)
            assert act_m in legal_m
            obs_opp = st.to_observation(-master_player)
            act_opp = random_bot(obs_opp, st.legal_actions(-master_player), rng)
            if master_player == 1:
                st.step(act_m, act_opp)
            else:
                st.step(act_opp, act_m)
        if st.winner == master_player:
            wins += 1

    win_rate = wins / games
    assert win_rate >= 0.90, f"Expected >= 90% win rate on standard gauntlet, got {wins}/{games}"


def test_loss_replay_trace_dump_and_roundtrip(tmp_path: Path) -> None:
    from scripts.replay_losses import dump_isolation_loss_trace, record_turn_entry, replay_loss_file

    st = IsolationFullState.new_random(seed=303)
    init = IsolationFullState(
        turn=st.turn,
        pos_a=st.pos_a,
        pos_b=st.pos_b,
        obstacles=st.obstacles,
        trails=st.trails,
        bomb_spawn_turn=st.bomb_spawn_turn,
        bomb_pickup_active=st.bomb_pickup_active,
        bomb_destroyed=st.bomb_destroyed,
        bomb_owner=st.bomb_owner,
    )
    st.begin_turn()
    leg_a = st.legal_actions(1)
    leg_b = st.legal_actions(-1)
    turns = [
        record_turn_entry(
            st_before=st,
            master_player=1,
            act_m=leg_a[0],
            act_opp=leg_b[0],
            elapsed_ms=2.5,
        )
    ]
    out_path = dump_isolation_loss_trace(
        archetype="UnitTestTier",
        seed=303,
        master_player=1,
        winner=-1,
        runner_mode="choose_action_from_obs",
        initial_state=init,
        turns=turns,
        out_dir=tmp_path,
    )
    assert out_path.exists()
    res = replay_loss_file(out_path, time_limit=0.15)
    assert res["seed"] == 303
    assert res["critical_turning_point_turn"] == 1


def test_own_bomb_detonation_turn_avoidance_under_fog() -> None:
    """Agent must avoid its own bomb blast on detonation turn even under fog-of-war."""
    from agentwars.games.isolation_arena import IsolationArenaState

    agent = IsolationMasterAgent()
    bomb_cell = rc_cell(5, 3)  # cell 48; 3x3 blast covers (4..6, 2..4)
    my_pos = rc_cell(6, 2)
    unsafe_inside = ("move", rc_cell(5, 2))
    safe_outside = ("move", rc_cell(6, 1))
    st = IsolationArenaState(
        turn=19,
        pos_a=rc_cell(0, 8),
        pos_b=my_pos,
        trails=(1 << bomb_cell) | (1 << rc_cell(7, 2)) | (1 << rc_cell(7, 3)),
        placed_bomb_cell=bomb_cell,
        placed_bomb_owner=-1,
        placed_bomb_placed_turn=17,
        placed_bomb_blast_turn=19,
        player=-1,
        my_player=-1,
    )
    chosen = agent.choose_action(st, valid_actions=[unsafe_inside, safe_outside], time_limit=0.2)
    assert chosen == safe_outside


def test_hardcore_16_opponents_roster_legal_and_distinct() -> None:
    """All 16 hardcore opponents load cleanly, reset cleanly, and return legal actions."""
    from agentwars.agents.isolation_opponents import OPPONENT_SPECS, make_isolation_opponent

    assert len(OPPONENT_SPECS) >= 15
    st = IsolationFullState.new_random(seed=99)
    obs = st.to_observation(-1)
    legal = st.legal_actions(-1)
    rng = random.Random(99)
    keys = set()
    for key, label, style, _ in OPPONENT_SPECS:
        assert key not in keys
        keys.add(key)
        assert label and style
        bot = make_isolation_opponent(key)
        bot.reset()
        act = bot.choose_action(obs, legal, rng, time_limit=0.1)
        assert act in legal
def test_deeper_search_detects_winning_bomb_action():
    """Deeper-ply simultaneous search must model bomb placements, not only moves."""
    import time
    agent = IsolationMasterAgent(max_depth=3)
    agent._deadline = time.perf_counter() + 5.0
    # Player A at (2, 2) = cell 20, owns bomb, can escape via 19 -> 18.
    # Player B at (2, 3) = cell 21 is boxed in by trails at 12, 22, 30 (cannot leave 3x3 blast of 20).
    # Depth-3 search with bomb models ("bomb", 2) at 20 -> 19 -> 18, blasting B on turn + 2!
    trails = (1 << 11) | (1 << 29) | (1 << 12) | (1 << 22) | (1 << 30)
    val_with_bomb = agent._alphabeta_raw(
        pos_a=20,
        pos_b=21,
        obstacles=0,
        trails=trails,
        bomb_owner=1,
        bomb_pickup=False,
        pb_cell=-1,
        pb_owner=0,
        pb_placed=-1,
        pb_blast=-1,
        turn=5,
        my_player=1,
        depth=3,
        alpha=-1e18,
        beta=1e18,
        vor_scale=12.0,
    )
    val_no_bomb = agent._alphabeta_raw(
        pos_a=20,
        pos_b=21,
        obstacles=0,
        trails=trails,
        bomb_owner=0,
        bomb_pickup=False,
        pb_cell=-1,
        pb_owner=0,
        pb_placed=-1,
        pb_blast=-1,
        turn=5,
        my_player=1,
        depth=3,
        alpha=-1e18,
        beta=1e18,
        vor_scale=12.0,
    )
    assert val_with_bomb > val_no_bomb


def test_step_raw_all_joint_action_modes():
    """Verify _step_raw handles move/bomb combinations, pickup collision, and explosions."""
    from agentwars.games.isolation_arena import CENTER_CELL

    # 1. Move vs Move collision on CENTER_CELL destroys pickup
    res_col = IsolationMasterAgent._step_raw(
        pos_a=CENTER_CELL - 1,
        pos_b=CENTER_CELL + 1,
        obstacles=0,
        trails=0,
        bomb_owner=0,
        bomb_pickup=True,
        pb_cell=-1,
        pb_owner=0,
        pb_placed=-1,
        pb_blast=-1,
        turn=3,
        my_player=1,
        my_act=("move", CENTER_CELL),
        opp_act=("move", CENTER_CELL),
    )
    assert res_col[3] == 0  # bomb_owner stays 0
    assert res_col[4] is False  # bomb_pickup destroyed

    # 2. Bomb vs Move places bomb and moves opponent
    res_bm = IsolationMasterAgent._step_raw(
        pos_a=20,
        pos_b=30,
        obstacles=0,
        trails=0,
        bomb_owner=1,
        bomb_pickup=False,
        pb_cell=-1,
        pb_owner=0,
        pb_placed=-1,
        pb_blast=-1,
        turn=4,
        my_player=1,
        my_act=("bomb", 2),
        opp_act=("move", 31),
    )
    assert res_bm[0] == 20
    assert res_bm[1] == 31
    assert res_bm[5] == 20  # pb_cell
    assert res_bm[6] == 1   # pb_owner
    assert res_bm[8] == 6   # pb_blast = 4 + 2

    # 3. Bomb vs Bomb (synthetic) both stay put and bomb is placed
    res_bb = IsolationMasterAgent._step_raw(
        pos_a=20,
        pos_b=30,
        obstacles=0,
        trails=0,
        bomb_owner=1,
        bomb_pickup=False,
        pb_cell=-1,
        pb_owner=0,
        pb_placed=-1,
        pb_blast=-1,
        turn=4,
        my_player=1,
        my_act=("bomb", 2),
        opp_act=("bomb", 3),
    )
    assert res_bb[0] == 20 and res_bb[1] == 30
    assert res_bb[5] >= 0


def test_belief_tracker_single_bit_departure_and_collision_safety() -> None:
    """F-3: Single-bit belief marks vacated square as trail only when we moved (no collision)."""
    from agentwars.agents.isolation_agent import BeliefTracker
    from agentwars.games.isolation_arena import IsolationObservation

    bt = BeliefTracker()
    obs1 = IsolationObservation(
        turn=1,
        my_player=1,
        my_pos=rc_cell(4, 3),
        opp_pos=rc_cell(4, 5),
        opp_start_pos=rc_cell(4, 5),
        obstacles=0,
        visible_trails=0,
        visible_mask=(1 << rc_cell(4, 3)) | (1 << rc_cell(4, 5)),
        bomb_pickup_pos=None,
        bomb_owner=0,
        placed_bomb_cell=None,
        placed_bomb_placed_turn=None,
        my_bomb_countdown=None,
        i_have_bomb=False,
    )
    bt.update(obs1)
    assert bt.opp_belief_mask == (1 << rc_cell(4, 5))

    # Turn 2: we moved to (3, 2) and opp disappeared into fog -> (4, 5) must be marked as trail
    obs2 = IsolationObservation(
        turn=2,
        my_player=1,
        my_pos=rc_cell(3, 2),
        opp_pos=None,
        opp_start_pos=rc_cell(4, 5),
        obstacles=0,
        visible_trails=(1 << rc_cell(4, 3)),
        visible_mask=(1 << rc_cell(3, 2)) | (1 << rc_cell(4, 3)),
        bomb_pickup_pos=None,
        bomb_owner=0,
        placed_bomb_cell=None,
        placed_bomb_placed_turn=None,
        my_bomb_countdown=None,
        i_have_bomb=False,
    )
    _, trails = bt.update(obs2)
    assert (trails & (1 << rc_cell(4, 5))) != 0


def test_fog_eval_preserves_centrality_on_open_board_with_small_belief() -> None:
    """J-2: On an open board (cap1 >= 24) with small belief, central moves outscore edge moves."""
    from agentwars.games.isolation_arena import IsolationArenaState

    agent = IsolationMasterAgent()
    st = IsolationArenaState(
        turn=3,
        pos_a=rc_cell(3, 3),
        pos_b=rc_cell(6, 6),
        trails=(1 << rc_cell(4, 3)) | (1 << rc_cell(5, 5)),
        player=1,
        my_player=1,
    )
    hyps = [(rc_cell(6, 6), 1.0)]
    center_score = agent._eval_fog_move(st, 1, rc_cell(4, 4), hyps)
    edge_score = agent._eval_fog_move(st, 1, rc_cell(2, 2), hyps)
    assert center_score > edge_score


def test_root_disconnected_chamber_exact_solver() -> None:
    """Root exact solver picks the longest Hamiltonian path in small disconnected chambers."""
    from agentwars.games.isolation_arena import ALL_CELLS_MASK, IsolationArenaState

    agent = IsolationMasterAgent()
    keep = {rc_cell(0, 0), rc_cell(0, 1), rc_cell(1, 1), rc_cell(2, 1), rc_cell(2, 2), rc_cell(8, 8)}
    obstacles = ALL_CELLS_MASK
    for c in keep:
        obstacles &= ~(1 << c)
    st = IsolationArenaState(
        turn=12,
        pos_a=rc_cell(0, 1),
        pos_b=rc_cell(8, 8),
        obstacles=obstacles,
        player=1,
        my_player=1,
    )
    chosen = agent.choose_action(
        st,
        valid_actions=[("move", rc_cell(0, 0)), ("move", rc_cell(1, 1))],
        time_limit=0.25,
    )
    assert chosen == ("move", rc_cell(0, 0))
    assert agent.last_search.completed_depth == 4
