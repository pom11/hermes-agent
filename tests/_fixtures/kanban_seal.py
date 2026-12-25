"""The kanban seal: proactive hermeticity for tests that create/dispatch cards.

Reactive guards (the conftest kanban write guard, ``tests/home_io_guard.py``)
refuse a write that reaches the real home — but they only bite when their
patched primitive is actually the one used: a card written through a lazily
imported module, or from a child process, escapes them. This seam removes the
dependency on that timing: every kanban-touching test asks for the
``sealed_kanban`` fixture (or calls :func:`seal_test_kanban_home` when it builds
a child env) and the *resolution itself* can no longer point at the operator's
board — HOME, HERMES_HOME and every board path env are pinned into a sandbox,
non-opt-in, before the test body runs.

Two clauses, mirroring the incident:
 • SEAL — :func:`seal_test_kanban_home` rewrites HOME/HERMES_HOME and every
   ``HERMES_KANBAN_*`` board root into the sandbox and strips worker identity
   (TASK/RUN_ID/CLAIM_LOCK/WORKSPACE), so an inherited dispatch env cannot
   make a test child believe it owns a real card.
 • REFUSE — if an explicitly requested kanban root resolves under the live
   account root, the seal aborts with :class:`KanbanLiveRootRefusal` before
   touching the filesystem. Forgetting to seal is no longer a silent path to
   the operator's queue.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Mapping

import pytest

# Board path resolvers (hermes_cli/kanban_db.py `_board_path`): these env pins
# outrank the sandbox root, so the seal must own every one of them.
BOARD_PIN_VARS = (
    "HERMES_KANBAN_DB",
    "HERMES_KANBAN_WORKSPACES_ROOT",
    "HERMES_KANBAN_ATTACHMENTS_ROOT",
)
# Scrub-only names: a dispatched/delegated worker env carries these and every
# one changes what a kanban call resolves or records. ``HERMES_KANBAN_LOGS_ROOT``
# is legacy (worker logs now resolve board-relative) and stays scrubbed.
SCRUB_VARS = (
    "HERMES_KANBAN_HOME",
    "HERMES_KANBAN_BOARD",
    "HERMES_KANBAN_LOGS_ROOT",
    "HERMES_KANBAN_TASK",
    "HERMES_KANBAN_WORKSPACE",
    "HERMES_KANBAN_RUN_ID",
    "HERMES_KANBAN_CLAIM_LOCK",
    "HERMES_KANBAN_DISPATCH_IN_GATEWAY",
    "HERMES_KANBAN_GOAL_MAX_TURNS",
    "HERMES_TENANT",
    "HERMES_DELEGATED_CHILD_CONTEXT",
)


class KanbanLiveRootRefusal(RuntimeError):
    """A kanban root resolving under the live Hermes root was requested.

    Raised by :func:`seal_test_kanban_home` BEFORE any filesystem write: a
    test never reaches the operator's board far enough to fail there.
    """


def _resolved(value: str | Path) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(str(value)))).resolve(strict=False)


def _under(candidate: Path, parent: Path) -> bool:
    try:
        return candidate == parent or candidate.is_relative_to(parent)
    except (OSError, ValueError):
        return False


def _refuse_if_live(candidate: Path, live_root: Path | None, what: str) -> None:
    if live_root is not None and _under(candidate, live_root):
        raise KanbanLiveRootRefusal(
            f"kanban seal: {what} resolves to {candidate}, under the live Hermes "
            f"root {live_root}. Refusing before any write — point the seal at a "
            "sandbox root instead (the `sealed_kanban` fixture does this for the "
            "whole test)."
        )


def seal_test_kanban_home(
    root: str | Path,
    *,
    live_root: str | Path | None = None,
    home: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict:
    """Seal HOME/HERMES_HOME and the board env under *root*; never the live root.

    Returns ``{"root", "kanban_root", "home", "hermes_home", "env"}`` — ``env``
    is a fully-sealed copy of the source environment, ready to hand a
    subprocess (``subprocess.run(..., env=sealed["env"])``). Pure w.r.t. the
    process: this function alone computes and refuses, it never mutates
    ``os.environ``; the ``sealed_kanban`` fixture (or :func:`apply_kanban_seal`)
    puts a seal onto the live env, restoring it afterwards.

    *live_root* is the operator's Hermes root (defaults to
    ``hermes_constants.account_default_hermes_home()`` — the ACCOUNT home via
    pwd, which a fake ``HOME`` deliberately does not move); the seal refuses
    when a requested kanban root would land under it. Tests inject a synthetic
    live root. *environ* defaults to ``os.environ`` and is only *read*.
    """
    src = os.environ if environ is None else environ
    sealed_root = _resolved(root)
    if live_root is None:
        from hermes_constants import account_default_hermes_home

        live = _resolved(account_default_hermes_home())
    else:
        live = _resolved(live_root)
    # A sandbox spelled inside the live root is the incident with extra steps.
    _refuse_if_live(sealed_root, live, "sealed test root")

    # Requested kanban roots (explicit pins win in production resolution, so
    # they are what a leak carries) must not point at the live board either.
    requested = src.get("HERMES_KANBAN_HOME", "").strip()
    _refuse_if_live(
        _resolved(requested) if requested else sealed_root / ".hermes",
        live,
        "requested kanban root",
    )
    pin = src.get("HERMES_KANBAN_DB", "").strip()
    _refuse_if_live(_resolved(pin) if pin else sealed_root / "unused", live, "kanban DB pin")

    kanban_root = sealed_root / ".hermes"
    sealed_home = _resolved(home) if home else sealed_root / "home"
    hermes_home = sealed_home / ".hermes"

    env = dict(src)
    # Strip first, then pin: a leaked worker pin must not outrank the seal.
    for name in (*BOARD_PIN_VARS, *SCRUB_VARS):
        env.pop(name, None)
    env["HOME"] = str(sealed_home)
    env["USERPROFILE"] = str(sealed_home)  # windows-footgun: HOME alone is POSIX-only
    env["HERMES_HOME"] = str(hermes_home)
    env["HERMES_KANBAN_HOME"] = str(kanban_root)
    env["HERMES_KANBAN_DB"] = str(kanban_root / "kanban.db")
    env["HERMES_KANBAN_WORKSPACES_ROOT"] = str(kanban_root / "kanban" / "workspaces")
    env["HERMES_KANBAN_ATTACHMENTS_ROOT"] = str(kanban_root / "kanban" / "attachments")

    return {
        "root": sealed_root,
        "kanban_root": kanban_root,
        "home": sealed_home,
        "hermes_home": hermes_home,
        "env": env,
    }


def apply_kanban_seal(sealed: dict, *, env_set: callable, env_del: callable) -> None:
    """Write a computed seal onto the live env and PROVE it.

    ``env_set``/``env_del`` are ``monkeypatch.setenv``/``delenv`` (fixture) or
    ``os.environ.__setitem__``/pop-shaped callables (standalone). Proof: read
    the production resolver back from the env the process now runs under — if
    kanban path resolution ever grows an escape hatch the seal does not own,
    this is where it surfaces.
    """
    env = sealed["env"]
    for name in (*BOARD_PIN_VARS, *SCRUB_VARS):
        env_del(name, raising=False)
    for name in ("HOME", "USERPROFILE", "HERMES_HOME", "HERMES_KANBAN_HOME", *BOARD_PIN_VARS):
        env_set(name, env[name])
    from hermes_cli import kanban_db as kb

    resolved = kb.kanban_db_path().resolve(strict=False)
    if not _under(resolved, sealed["kanban_root"]):
        raise RuntimeError(
            f"kanban seal: resolution escaped the seal — kanban_db_path()={resolved} "
            f"is outside {sealed['kanban_root']}. The board-path resolver gained a "
            "path the seal does not own; extend BOARD_PIN_VARS here."
        )


@pytest.fixture
def sealed_kanban(tmp_path, monkeypatch):
    """Seal this test's kanban surface into its tmp dir — non-opt-in, complete.

    Usage (pytest registers fixtures by the importing module's attribute
    name; the fixture name avoids colliding with a test body's own
    ``sealed`` variable)::

        from tests._fixtures.kanban_seal import sealed_kanban

        def test_x(sealed_kanban):
            ...  # sealed_kanban["env"] is the child-ready sealed environment

    Refuses (:class:`KanbanLiveRootRefusal`) rather than pointing at the
    operator board.
    """
    sealed = seal_test_kanban_home(tmp_path / "kanban-seal")
    with contextlib.ExitStack() as stack:
        mp = stack.enter_context(monkeypatch.context())
        apply_kanban_seal(
            sealed,
            env_set=mp.setenv,
            env_del=lambda name, raising=True: mp.delenv(name, raising=raising),
        )
        yield sealed
