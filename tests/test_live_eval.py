"""Unit and micro-benchmark tests for zero-allocation tactical evaluator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from statistics import median
import time

from agentwars.games.live_eval import evaluate_live_board
from agentwars.games.live_game import _get_windows


def _make_board(rows: int, cols: int, placements: dict[tuple[int, int], int]) -> tuple[int, ...]:
    b = [0] * (rows * cols)
    for (r, c), val in placements.items():
        b[r * cols + c] = val
    return tuple(b)


def test_open_ended_threat_outscores_half_blocked():
    rows, cols, win_k = 6, 6, 4
    windows = _get_windows(rows, cols, win_k)

    # Open-ended 2-in-a-row: _ X X _ on row 2 (cols 1..4 -> 0, 1, 1, 0)
    open_2 = _make_board(rows, cols, {(2, 2): 1, (2, 3): 1})
    # Half-blocked 2-in-a-row: O X X _ on row 2 (col 1 blocked by -1)
    blocked_2 = _make_board(rows, cols, {(2, 1): -1, (2, 2): 1, (2, 3): 1})

    score_open_2 = evaluate_live_board(open_2, rows, cols, win_k, 1, windows)
    score_blocked_2 = evaluate_live_board(blocked_2, rows, cols, win_k, 1, windows)
    assert score_open_2 > score_blocked_2 + 25.0

    # Open-ended 3-in-a-row: _ X X X _ on row 2 (cols 1..5)
    open_3 = _make_board(rows, cols, {(2, 2): 1, (2, 3): 1, (2, 4): 1})
    # Half-blocked 3-in-a-row: O X X X _ on row 2 (col 1 blocked by -1)
    blocked_3 = _make_board(rows, cols, {(2, 1): -1, (2, 2): 1, (2, 3): 1, (2, 4): 1})

    score_open_3 = evaluate_live_board(open_3, rows, cols, win_k, 1, windows)
    score_blocked_3 = evaluate_live_board(blocked_3, rows, cols, win_k, 1, windows)
    assert score_open_3 > score_blocked_3 + 200.0


def test_split_threat_detection():
    rows, cols, win_k = 5, 5, 4
    windows = _get_windows(rows, cols, win_k)

    # Split threat X X _ X on row 0 (cols 0, 1, [2], 3) vs blocked edge X X X _ at (0,0..2) with (0,4)=-1
    split_board = _make_board(rows, cols, {(0, 0): 1, (0, 1): 1, (0, 3): 1, (0, 4): -1})
    edge_board = _make_board(rows, cols, {(0, 0): 1, (0, 1): 1, (0, 2): 1, (0, 4): -1})

    split_score = evaluate_live_board(split_board, rows, cols, win_k, 1, windows)
    edge_score = evaluate_live_board(edge_board, rows, cols, win_k, 1, windows)
    assert split_score > edge_score


def test_fork_intersection_and_tempo_bonus():
    rows, cols, win_k = 5, 5, 4
    windows = _get_windows(rows, cols, win_k)

    # Intersecting fork at (2, 2): horizontal (2, 0), (2, 1) and vertical (0, 2), (1, 2)
    fork_board = _make_board(rows, cols, {(2, 0): 1, (2, 1): 1, (0, 2): 1, (1, 2): 1})
    # Non-intersecting: horizontal (2, 0), (2, 1) and horizontal (4, 0), (4, 1)
    non_fork_board = _make_board(rows, cols, {(2, 0): 1, (2, 1): 1, (4, 0): 1, (4, 1): 1})

    fork_score = evaluate_live_board(fork_board, rows, cols, win_k, 1, windows)
    non_fork_score = evaluate_live_board(non_fork_board, rows, cols, win_k, 1, windows)
    assert fork_score > non_fork_score

    # Tempo bonus: on an empty board, the side to move has positive tempo score
    empty = (0,) * (rows * cols)
    assert evaluate_live_board(empty, rows, cols, win_k, 1, windows) > 0.0
    assert evaluate_live_board(empty, rows, cols, win_k, -1, windows) > 0.0


def test_evaluate_live_board_speed_1000_calls_7x7_under_budget():
    rows, cols, win_k = 7, 7, 4
    windows = _get_windows(rows, cols, win_k)
    board = _make_board(
        rows,
        cols,
        {
            (3, 3): 1,
            (3, 4): 1,
            (2, 3): -1,
            (4, 2): -1,
            (2, 2): 1,
            (5, 5): -1,
        },
    )

    # Warmup
    evaluate_live_board(board, rows, cols, win_k, 1, windows)

    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(1000):
            evaluate_live_board(board, rows, cols, win_k, 1, windows)
        samples.append((time.perf_counter() - t0) * 1000.0)
    elapsed_ms = median(samples)
    # Full-suite gauntlet tests can leave Windows CPU frequency throttled;
    # retain a useful gross-regression bound without making CI noise flaky.
    assert elapsed_ms < 85.0, (
        f"Median of five 1,000-call 7x7 runs was {elapsed_ms:.2f}ms (>= 85ms); "
        f"samples={samples!r}"
    )


def test_evaluate_live_board_is_deterministic_under_parallel_search():
    rows, cols, win_k = 7, 7, 4
    windows = _get_windows(rows, cols, win_k)
    board = _make_board(rows, cols, {(3, 3): 1, (3, 4): 1, (2, 3): -1, (4, 2): -1})
    expected = evaluate_live_board(board, rows, cols, win_k, 1, windows)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: evaluate_live_board(board, rows, cols, win_k, 1, windows),
                range(256),
            )
        )
    assert results == [expected] * len(results)
