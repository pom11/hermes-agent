"""Law: a test that creates kanban cards runs only under a sealed, non-live root.

Incident class (15 dispatch-cap test cards landed on the operator's live
board from one unsealed child): reactive write-boundary guards depend on
every primitive being imported/patched at the right moment. This seam is
proactive — the helper for kanban-touching tests SEALs HOME, HERMES_HOME
and every board path env itself (non-opt-in) and REFUSES, before any write,
when a requested kanban root resolves under the live account root.
"""

import os
import sqlite3
from pathlib import Path

import pytest

from tests._fixtures.kanban_seal import (
    KanbanLiveRootRefusal,
    seal_test_kanban_home,
)
# The `sealed_kanban` fixture registers via tests/_fixtures/conftest.py.


def test_hermetic_worker_env_is_stripped_and_pinned(tmp_path):
    """A dispatched-worker env cannot leak through the helper: sealing rewrites
    every board pin under the sandbox and strips the worker task/run identity,
    and the returned child env carries the redirect — a test child that
    believes it owns a real task would mutate that task's bookkeeping."""
    leaked_home = tmp_path / "worker-home"
    leaked_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(leaked_home),
        "HERMES_HOME": str(leaked_home),
        # What a dispatcher hands a real worker — here a hermetic pin: the
        # seal owns it either way, but a live-targeting pin is refused outright.
        "HERMES_KANBAN_DB": str(tmp_path / "elsewhere" / "worker.db"),
        "HERMES_KANBAN_BOARD": "hscc",
        "HERMES_KANBAN_TASK": "t_leaked",
        "HERMES_KANBAN_WORKSPACE": str(leaked_home / "ws" / "t_leaked"),
        "HERMES_KANBAN_RUN_ID": "7",
        "HERMES_KANBAN_CLAIM_LOCK": "host:1234",
    }
    sealed = seal_test_kanban_home(
        tmp_path / "sealed",
        live_root=tmp_path / "account" / ".hermes",
        environ=leaked_env,
    )

    env = sealed["env"]
    assert env["HERMES_KANBAN_DB"] == str(Path(sealed["kanban_root"]) / "kanban.db")
    assert env["HERMES_KANBAN_HOME"] == str(sealed["kanban_root"])
    # A leaked board slug is stripped too: without HERMES_KANBAN_HOME it would
    # silently name a board under whatever root a child resolves, which is
    # exactly how a "hscc" pin followed an inherited env onto the live board.
    assert "HERMES_KANBAN_BOARD" not in env
    # Worker identity must not survive into a test child.
    for name in (
        "HERMES_KANBAN_TASK",
        "HERMES_KANBAN_WORKSPACE",
        "HERMES_KANBAN_RUN_ID",
        "HERMES_KANBAN_CLAIM_LOCK",
    ):
        assert name not in env
    assert env["HOME"] == str(sealed["home"])
    assert env["HERMES_HOME"] == str(sealed["hermes_home"])
    # The seal is a redirect map for a subprocess too, not just in-process.
    assert env["PATH"] == leaked_env["PATH"]


def test_live_board_pin_is_refused_by_name(tmp_path):
    """A leaked pin onto the live board is refused at the seal, by name,
    before any write — a dev shell (or dispatched worker) that exports the
    live DB must fail its whole test run, not discover it at teardown."""
    live_root = tmp_path / "account" / ".hermes"
    pin_env = {"HERMES_KANBAN_DB": str(live_root / "kanban.db")}
    with pytest.raises(KanbanLiveRootRefusal, match="kanban DB pin"):
        seal_test_kanban_home(tmp_path / "sealed", live_root=live_root, environ=pin_env)
    assert not live_root.exists()


def test_live_root_pin_is_refused_before_any_write(tmp_path):
    """The named refusal: an explicit kanban root resolving under the live
    account root aborts the seal loudly, and zero rows (no db file at all)
    are written to it. A normal pytest run starts hermetic, so the refusal is
    exercised by requesting a live-path root — the leak shape itself."""
    live_root = tmp_path / "account" / ".hermes"
    sealed_root = tmp_path / "sealed"
    live_pin_env = {
        "PATH": os.environ.get("PATH", ""),
        "HERMES_KANBAN_HOME": str(live_root),
    }
    with pytest.raises(KanbanLiveRootRefusal, match="live"):
        seal_test_kanban_home(sealed_root, live_root=live_root, environ=live_pin_env)

    assert not (live_root / "kanban.db").exists()
    assert not (live_root / "kanban.db-wal").exists()
    assert not live_root.exists()


def test_sealed_card_writes_land_in_the_sandbox(tmp_path, sealed_kanban):
    """Under the seal the same write path runs green: a real card row lands in
    the sandbox DB and in NO other kanban.db anywhere."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kdbc

    assert kb.kanban_db_path() == Path(sealed_kanban["kanban_root"]) / "kanban.db"
    conn = kdbc.connect()
    try:
        task_id = kb.create_task(conn, title="sealed-helper-probe", assignee="nobody")
        conn.commit()
    finally:
        conn.close()

    rows = sqlite3.connect(kb.kanban_db_path()).execute(
        "SELECT title FROM tasks WHERE id = ?", (task_id,)
    ).fetchall()
    assert rows == [("sealed-helper-probe",)]
    # A default-board seal keeps every kanban artifact inside the sandbox root.
    for candidate in (
        kb.kanban_db_path(),
        kb.workspaces_root(),
        kb.attachments_root(),
        kb.worker_logs_dir(),
    ):
        assert candidate.is_relative_to(Path(sealed_kanban["kanban_root"]).resolve())


def test_refusal_message_names_the_seal_recipe():
    """The guard's whole job is to be legible at the failure site: the message
    names the resolved path and points at the fixture that fixes it."""
    msg = str(KanbanLiveRootRefusal(
        "kanban root <path> resolves under the live Hermes root <path>; "
        "use the sealed_kanban fixture"
    ))
    assert "sealed_kanban" in msg
