"""Smoke tests for virtual_league, train_selfplay, and web_arena telemetry."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

from scripts.train_selfplay import canonicalize_grid_move, train
from scripts.virtual_league import make_factory, run_league, update_elo
from scripts.web_arena import ArenaHandler, MATCH_HISTORY, run_competition


def test_virtual_league_elo_and_p95_p99(tmp_path):
    assert make_factory("live5")().rows == 5
    assert make_factory("live6")().rows == 6

    ra, rb = update_elo(1200.0, 1200.0, 1.0)
    assert ra > 1200.0 and rb < 1200.0

    mem_file = str(tmp_path / "league_mem.json")
    summary = run_league(
        game="live6",
        rounds=1,
        games_per_pair=2,
        time_limit=0.05,
        memory_path=mem_file,
    )
    assert summary["game"] == "live6"
    assert len(summary["standings"]) == 5
    for row in summary["standings"]:
        assert "elo" in row
        assert "p95_ms" in row
        assert "p99_ms" in row
        assert row["p99_ms"] >= row["p95_ms"]


def test_train_selfplay_symmetry_and_all_live_sizes(tmp_path):
    # Symmetric corner moves on 3x3 must canonicalize to the exact same key & action
    b_tl = (1, 0, 0, 0, 0, 0, 0, 0, 0)
    b_br = (0, 0, 0, 0, 0, 0, 0, 0, 1)
    k1, a1 = canonicalize_grid_move(b_tl, 1, 0, 0, rows=3, cols=3)
    k2, a2 = canonicalize_grid_move(b_br, 1, 0, 8, rows=3, cols=3)
    assert k1 == k2 and a1 == a2

    out_path = tmp_path / "trained_book.json"
    mem = train(
        game="all",
        epochs=1,
        games_per_epoch=2,
        time_limit=0.05,
        output_path=str(out_path),
    )
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data) == len(mem) and len(mem) > 0


def test_web_arena_elo_endpoint(tmp_path, monkeypatch):
    import scripts.web_arena as wa

    mem_file = str(tmp_path / "web_mem.json")
    monkeypatch.setattr(wa, "MEMORY_PATH", mem_file)
    monkeypatch.setattr(wa, "SHARED_MEMORY", wa.ExperienceMemory(mem_file))
    MATCH_HISTORY.clear()

    res = run_competition(
        game_key="live5",
        opp_kind="random",
        rounds=1,
        games_per_round=2,
        time_limit=0.05,
    )
    assert len(res["rounds"]) == 1
    assert len(MATCH_HISTORY) == 1

    # Exercise ArenaHandler.do_GET("/api/elo") directly without binding a TCP socket
    handler = object.__new__(ArenaHandler)
    handler.path = "/api/elo"
    handler.headers = {"Host": "127.0.0.1"}
    handler.server = SimpleNamespace(allow_remote=False, remote_token="")
    handler.request_version = "HTTP/1.1"
    handler.wfile = io.BytesIO()
    statuses: list[int] = []
    handler.send_response = lambda code, message=None: statuses.append(code)
    handler.send_header = lambda k, v: None
    handler.end_headers = lambda: None

    handler.do_GET()
    assert statuses == [200]
    payload = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert "elo" in payload
    assert "standings" in payload
    assert payload["total_matches"] >= 1
