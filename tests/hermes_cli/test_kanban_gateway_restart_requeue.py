"""Tests: a worker killed while a gateway restart marker is fresh returns to its
source phase as a ``gateway_restart`` requeue — never a counted failure, never
``gave_up``.

A guard- or operator-initiated gateway restart SIGTERMs the workers it owns.
Before this, the next dispatcher tick reclaimed each of them as a plain
``crashed`` run and charged ``consecutive_failures``; a card already at the
breaker limit flipped to ``blocked`` + ``gave_up`` for an expected operational
event. The restart now leaves a marker that survives the bounce
(``gateway.status.write_gateway_restart_marker``, written beside every planned
stop and consumed by nobody — reader-side TTL only); the crash sweep attributes
a plain-crash kill to a fresh marker and books it like the rate-limited class:
back to the source phase, named reason on the card, breaker untouched.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def _dead_worker(conn, tid):
    """Claim ``tid`` and attach a PID that is provably dead (reaped child)."""
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w")
    dead = subprocess.Popen(["true"])
    dead.wait()
    kbd._set_worker_pid(conn, tid, dead.pid)
    return dead.pid


def _write_restart_marker(written_at: str | None = None) -> Path:
    from gateway.status import _get_gateway_restart_marker_path

    path = _get_gateway_restart_marker_path()
    payload = {
        "target_pid": os.getpid(), "target_start_time": None,
        "stopper_pid": os.getpid(), "reason": "guard-initiated gateway restart",
    }
    payload["written_at"] = written_at or datetime.now(UTC).isoformat()
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _events(conn, tid):
    return [r["kind"] for r in conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,)
    ).fetchall()]


def _last_run(conn, tid):
    return conn.execute(
        "SELECT outcome, error FROM task_runs WHERE task_id = ? "
        "AND ended_at IS NOT NULL ORDER BY id DESC LIMIT 1", (tid,)
    ).fetchone()


# ── marker writer (gateway.status) ───────────────────────────────────────────

def test_planned_stop_also_writes_surviving_restart_marker(kanban_home):
    from gateway.status import (
        _get_gateway_restart_marker_path, _get_planned_stop_marker_path,
        gateway_restart_reason_within, write_planned_stop_marker,
    )

    assert write_planned_stop_marker(os.getpid()) is True
    assert _get_planned_stop_marker_path().exists()  # existing behaviour intact
    marker = _get_gateway_restart_marker_path()
    assert marker.exists()  # the new survivor, written beside it
    reason = gateway_restart_reason_within(1800)
    assert reason and "planned gateway stop/restart" in reason


def test_expired_or_malformed_marker_is_none_and_swept(kanban_home):
    from gateway.status import gateway_restart_reason_within

    stale = _write_restart_marker(
        written_at=(datetime.now(UTC) - timedelta(hours=2)).isoformat())
    assert gateway_restart_reason_within(1800) is None
    assert not stale.exists()  # an expired marker describes nothing any more

    stale.write_text("not json", encoding="utf-8")
    assert gateway_restart_reason_within(1800) is None
    assert not stale.exists()


# ── consumer (crash sweep) ───────────────────────────────────────────────────

def test_plain_crash_under_fresh_marker_requeues_without_counting(conn):
    tid = kb.create_task(conn, title="died in restart", assignee="w")
    _dead_worker(conn, tid)
    _write_restart_marker()

    kbd.detect_crashed_workers(conn)

    task = conn.execute(
        "SELECT status, consecutive_failures, last_failure_error FROM tasks WHERE id = ?",
        (tid,),
    ).fetchone()
    assert task["status"] == "ready"
    assert task["consecutive_failures"] == 0
    assert "gateway restart" in task["last_failure_error"]
    run = _last_run(conn, tid)
    assert run["outcome"] == "gateway_restart"
    kinds = _events(conn, tid)
    assert "gateway_restart" in kinds
    assert "crashed" not in kinds
    assert tid not in kbd.detect_crashed_workers._last_auto_blocked


def test_no_marker_still_books_a_counted_crash(conn):
    tid = kb.create_task(conn, title="genuine crash", assignee="w")
    _dead_worker(conn, tid)

    kbd.detect_crashed_workers(conn)

    task = conn.execute(
        "SELECT consecutive_failures FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert task["consecutive_failures"] == 1
    assert "crashed" in _events(conn, tid)
    assert _last_run(conn, tid)["outcome"] == "crashed"


def test_stale_marker_still_books_a_counted_crash(conn):
    tid = kb.create_task(conn, title="hours-later crash", assignee="w")
    _dead_worker(conn, tid)
    _write_restart_marker(
        written_at=(datetime.now(UTC) - timedelta(hours=2)).isoformat())

    kbd.detect_crashed_workers(conn)

    task = conn.execute(
        "SELECT consecutive_failures FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert task["consecutive_failures"] == 1
    assert _last_run(conn, tid)["outcome"] == "crashed"


def test_restart_requeue_at_the_breaker_limit_never_reaches_gave_up(conn):
    """The card's whole point: a card AT the trip threshold does not flip."""
    tid = kb.create_task(conn, title="at the limit", assignee="w")
    conn.execute(
        "UPDATE tasks SET consecutive_failures = ? WHERE id = ?",
        (kb.DEFAULT_FAILURE_LIMIT, tid),
    )
    _dead_worker(conn, tid)
    _write_restart_marker()

    kbd.detect_crashed_workers(conn)
    kb.recompute_ready(conn)  # the path that would auto-resume/recheck a tripped card

    task = conn.execute(
        "SELECT status, consecutive_failures FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert task["status"] == "ready"
    assert task["consecutive_failures"] == kb.DEFAULT_FAILURE_LIMIT  # not incremented
    kinds = _events(conn, tid)
    assert "gave_up" not in kinds
    assert "blocked" not in kinds


def test_worker_self_classification_outranks_the_marker(conn, monkeypatch):
    """A worker that classified its own death (quota wall) keeps its booking even
    when a restart marker is fresh — the marker only explains PLAIN crashes."""
    tid = kb.create_task(conn, title="quota wall during restart", assignee="w")
    _dead_worker(conn, tid)
    _write_restart_marker()

    def fake(p, claimer, exit_code=None, *, task_id=None, board=None):
        return kbd._DeadWorker(
            "rate_limited", 75, "pid p exited rate-limited (quota wall)",
            "rate_limited", {"pid": p, "claimer": claimer}, rate_limited=True,
        )

    monkeypatch.setattr(kbd, "_classify_dead_worker", fake)
    kbd.detect_crashed_workers(conn)

    run = _last_run(conn, tid)
    assert run["outcome"] == "rate_limited"
    assert "gateway_restart" not in _events(conn, tid)
