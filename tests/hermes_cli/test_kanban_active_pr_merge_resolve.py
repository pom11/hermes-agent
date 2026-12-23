"""The ``active_pr`` resolution is bound to the CARD'S OWN published PR.

Reviewer 12-24 finding #1: a MERGED answer used to be sufficient — one merged
PR from any repo/branch satisfied any card. This file pins the fix: a merged
URL may only close a card whose row proves the URL is its own published PR
(``completion_contract`` repo / exact PR URL, ``branch_name`` vs the PR head
ref). Every other merged URL is refused with a named reason and leaves the
card ``blocked`` for an operator — never ``done``.

The rest of the 0013 law stands unchanged: ``OPEN``/``CLOSED``/``UNKNOWN``
keep holding, dry runs never probe, probes are TTL-cached, the
``respawn_guarded`` diagnostic is written once, and a resolved event is a
terminal hold.

``gh`` is never invoked: every case fakes the ``_pr_state_fn`` /
``_pr_branch_fn`` seams (and the acceptance module's ``_api`` where a bound
completion runs the native acceptance gate).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_pr_acceptance as kpa

PR = "https://github.com/example/repo/pull/44"
OTHER_NUMBER = "https://github.com/example/repo/pull/99"
FOREIGN = "https://github.com/other/elsewhere/pull/9"
REPO = "example/repo"
SHA = "a" * 40


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB and clean probe caches."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    kbd._PR_STATE_TTL_CACHE.clear()
    kbd._PR_BRANCH_TTL_CACHE.clear()
    yield home
    kbd._PR_STATE_TTL_CACHE.clear()
    kbd._PR_BRANCH_TTL_CACHE.clear()


@pytest.fixture(autouse=True)
def _profile_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {})


def _install_state(monkeypatch: pytest.MonkeyPatch, state, calls: list) -> None:
    def _fn(url: str, *, assignee=None):
        calls.append((url, assignee))
        if isinstance(state, Exception):
            raise state
        return state

    monkeypatch.setattr(kbd, "_pr_state_fn", lambda: _fn)


def _install_branch(monkeypatch: pytest.MonkeyPatch, head, calls: list) -> None:
    def _fn(url: str, *, assignee=None):
        calls.append((url, assignee))
        if isinstance(head, Exception):
            raise head
        return head

    monkeypatch.setattr(kbd, "_pr_branch_fn", lambda: _fn)


def _install_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Green native acceptance: one required check, passing on the exact head.

    Fakes the acceptance module's own ``_api`` choke point — no gh, no socket.
    """
    def _fake_api(endpoint, *, query=None, paginate=False, profile_home=None):
        if endpoint == "graphql":
            return {"data": {"repository": {"pullRequest": {
                "headRefOid": SHA, "baseRefName": "main", "state": "MERGED",
                "baseRef": {"branchProtectionRule": {"requiredStatusChecks": [
                    {"context": "required", "app": {"databaseId": 1}}]}}}}}}
        if "/rules/branches/" in endpoint:
            return [[]]
        if "/check-runs" in endpoint:
            return [{"total_count": 1, "check_runs": [{
                "id": 42, "name": "required", "head_sha": SHA, "app": {"id": 1},
                "status": "completed", "conclusion": "success",
                "html_url": "https://github.com/example/repo/actions/runs/42"}]}]
        if "/statuses" in endpoint:
            return [[]]
        if "/pulls/" in endpoint:
            return {"head": {"sha": SHA}, "base": {"ref": "main"},
                    "state": "closed", "merged": True}
        raise AssertionError(f"unexpected endpoint {endpoint!r}")

    monkeypatch.setattr(kpa, "_api", _fake_api)
    monkeypatch.setattr(kpa, "_assignee_profile_home", lambda assignee: None)


def _card_with_pr(conn, title: str = "already PRed", **kwargs) -> str:
    if kwargs.get("branch_name"):
        # ``branch_name`` is only a legal column on worktree-shaped cards.
        kwargs.setdefault("workspace_kind", "worktree")
    tid = kb.create_task(conn, title=title, assignee="dev", **kwargs)
    kb.add_comment(conn, tid, author="dev", body=f"Opened {PR} for review.")
    return tid


def _foreign_only_card(conn) -> str:
    """The vulnerable shape: nothing on the card names a repo or branch."""
    tid = kb.create_task(conn, title="no identity", assignee="dev")
    kb.add_comment(conn, tid, author="outsider", body=f"Opened {FOREIGN} for review.")
    return tid


def _events(conn, tid: str, kind: str | None = None) -> list[tuple[str, dict | None]]:
    rows = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id", (tid,)
    ).fetchall()
    out = [(r["kind"], json.loads(r["payload"]) if r["payload"] else None) for r in rows]
    return out if kind is None else [e for e in out if e[0] == kind]


def _status(conn, tid: str) -> str:
    return conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()["status"]


def _tick(conn, **kwargs):
    return kbd.dispatch_once(conn, **kwargs)


def _assert_refused(conn, tid: str, reason: str) -> None:
    assert _status(conn, tid) == "blocked"
    resolved = _events(conn, tid, "active_pr_resolved")
    assert len(resolved) == 1
    payload = resolved[0][1]
    assert payload["action"] == "blocked"
    assert payload["reason"] == reason
    row = conn.execute(
        "SELECT block_kind FROM tasks WHERE id = ?", (tid,)
    ).fetchone()
    assert row["block_kind"] == "needs_input"


# ---------------------------------------------------------------------------
# Bound identity completes (the only shapes that can still auto-close).
# ---------------------------------------------------------------------------

def test_merged_own_pr_with_bound_identity_completes(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact-URL contract: repo + number are the card's own; completion runs
    the native acceptance gate on that PR and the card closes ``done``."""
    calls: list = []
    _install_state(monkeypatch, "MERGED", calls)
    _install_acceptance(monkeypatch)
    spawned: list = []

    with kbc.connect() as conn:
        tid = _card_with_pr(conn, completion_contract=PR)
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"

        res = _tick(conn, spawn_fn=lambda *a, **k: spawned.append(a))

        assert spawned == []
        assert tid not in [s[0] for s in res.spawned]
        assert _status(conn, tid) == "done"
        resolved = _events(conn, tid, "active_pr_resolved")
        assert len(resolved) == 1
        assert resolved[0][1] == {"pr": PR, "state": "MERGED", "action": "completed"}
        # An exact-URL binding never needs the branch read.
        assert calls == [(PR, "dev")]


def test_repo_contract_matching_branch_completes(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OWNER/REPO contract + card branch == PR head ref: identity proven,
    native acceptance decides the rest, the card closes ``done``."""
    _install_state(monkeypatch, "MERGED", [])
    _install_branch(monkeypatch, "wt/card-a", [])
    _install_acceptance(monkeypatch)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn, completion_contract=REPO, branch_name="wt/card-a")
        _tick(conn)
        assert _status(conn, tid) == "done"
        assert _events(conn, tid, "active_pr_resolved")[0][1]["action"] == "completed"


# ---------------------------------------------------------------------------
# Foreign / unprovable URLs refuse, each named.
# ---------------------------------------------------------------------------

def test_foreign_merged_url_closes_nothing_on_an_unbound_card(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regression proper: pre-fix, one merged PR from any repo satisfied
    this card. Post-fix there is no repo identity on the row, so the URL is
    refused ``unbound-repo`` — without even probing the head ref."""
    state_calls: list = []
    branch_calls: list = []
    _install_state(monkeypatch, "MERGED", state_calls)
    _install_branch(monkeypatch, "wt/card-a", branch_calls)

    with kbc.connect() as conn:
        tid = _foreign_only_card(conn)
        res = _tick(conn)

        assert res.spawned == []
        _assert_refused(conn, tid, "unbound-repo")
        assert _events(conn, tid, "pr_acceptance") == []
        assert branch_calls == []


def test_foreign_repo_refuses(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Contract binds example/repo; the merged comment URL lives in another
    repo entirely -> ``repo-mismatch``, no completion."""
    branch_calls: list = []
    _install_state(monkeypatch, "MERGED", [])
    _install_branch(monkeypatch, "wt/card-a", branch_calls)

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign repo", assignee="dev",
                             completion_contract=PR)
        kb.add_comment(conn, tid, author="outsider", body=f"Opened {FOREIGN} for review.")
        _tick(conn)

        _assert_refused(conn, tid, "repo-mismatch")
        assert branch_calls == []


def test_foreign_number_refuses_before_any_completion(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A card whose contract binds .../pull/44 is not closed by .../pull/99,
    even merged, even same-repo, even when 99 is the only URL on the card."""
    _install_state(monkeypatch, "MERGED", [])
    _install_branch(monkeypatch, "wt/card-a", [])

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="wrong link", assignee="dev",
                             completion_contract=PR)
        kb.add_comment(conn, tid, author="dev",
                       body=f"Opened {OTHER_NUMBER} for review.")
        _tick(conn)

        _assert_refused(conn, tid, "number-mismatch")


def test_repo_contract_without_branch_refuses(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OWNER/REPO binds the repo, but with no ``branch_name`` on the card a
    repo match alone cannot prove ownership -> ``unbound-branch``."""
    branch_calls: list = []
    _install_state(monkeypatch, "MERGED", [])
    _install_branch(monkeypatch, "wt/card-a", branch_calls)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn, completion_contract=REPO)
        _tick(conn)

        _assert_refused(conn, tid, "unbound-branch")
        assert branch_calls == []


def test_repo_contract_foreign_head_ref_refuses(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same repo, merged, but the PR's head ref belongs to another card's
    branch -> ``branch-mismatch``."""
    branch_calls: list = []
    _install_state(monkeypatch, "MERGED", [])
    _install_branch(monkeypatch, "wt/card-b", branch_calls)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn, completion_contract=REPO, branch_name="wt/card-a")
        _tick(conn)

        _assert_refused(conn, tid, "branch-mismatch")
        assert [c[0] for c in branch_calls] == [PR]


def test_branch_seam_unavailable_refuses(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repo-bound card whose head-ref seam cannot even import is refused
    ``branch-unknown`` — never completed on a repo match alone."""
    _install_state(monkeypatch, "MERGED", [])
    monkeypatch.setattr(kbd, "_pr_branch_fn", lambda: None)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn, completion_contract=REPO, branch_name="wt/card-a")
        _tick(conn)

        _assert_refused(conn, tid, "branch-unknown")


# ---------------------------------------------------------------------------
# The unchanged 0013 law.
# ---------------------------------------------------------------------------

def test_second_tick_after_resolution_writes_nothing(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list = []
    _install_state(monkeypatch, "MERGED", calls)
    _install_acceptance(monkeypatch)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn, completion_contract=PR)
        assert _tick(conn).spawned == []
        before = _events(conn, tid)

        res = _tick(conn)
        assert res.spawned == []
        assert _events(conn, tid) == before
        assert len(_events(conn, tid, "active_pr_resolved")) == 1


def test_open_pr_keeps_holding(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    branch_calls: list = []
    _install_state(monkeypatch, "OPEN", calls)
    _install_branch(monkeypatch, "wt/card-a", branch_calls)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn)
        res = _tick(conn)

        assert res.spawned == []
        assert dict(res.respawn_guarded).get(tid) == "active_pr"
        assert _status(conn, tid) == "ready"
        assert _events(conn, tid, "active_pr_resolved") == []
        # Identity is only checked once a merge is proven — never on OPEN.
        assert branch_calls == []


@pytest.mark.parametrize("state", ["WAT", RuntimeError("gh exploded")])
def test_unreadable_pr_state_fails_closed(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch, state
) -> None:
    """Fail closed: ``UNKNOWN`` must never resolve a card.

    A garbage answer and a raising seam stand in for the real function's
    ``UNKNOWN`` (auth/transport/shape). The seam-unavailable case (``None``)
    is covered separately below.
    """
    calls: list = []
    _install_state(monkeypatch, state, calls)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn)
        res = _tick(conn)

        assert res.spawned == []
        assert dict(res.respawn_guarded).get(tid) == "active_pr"
        assert _status(conn, tid) == "ready"
        assert _events(conn, tid, "active_pr_resolved") == []


def test_seam_unavailable_fails_closed(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kbd, "_pr_state_fn", lambda: None)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn)
        res = _tick(conn)

        assert res.spawned == []
        assert dict(res.respawn_guarded).get(tid) == "active_pr"
        assert _status(conn, tid) == "ready"
        assert _events(conn, tid, "active_pr_resolved") == []


def test_resolved_event_is_a_terminal_hold(kanban_home: Path) -> None:
    """D5: a failed resolution can never re-enter the spawn path.

    The card keeps a fresh PR comment (inside the guard window) and carries an
    ``active_pr_resolved`` event at/after it — e.g. the completion failed and
    the block did not stick. The guard must name the new terminal reason, and
    no tick may spawn it even if the PR now reads MERGED again.
    """
    calls: list = []
    with kbc.connect() as conn:
        tid = _card_with_pr(conn)
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "active_pr_resolved",
                             {"pr": PR, "state": "MERGED", "action": "blocked"})

        assert kbd.check_respawn_guard(conn, tid) == "active_pr_resolved"
        res = _tick(conn, spawn_fn=lambda *a, **k: calls.append(a))
        assert res.spawned == []
        assert dict(res.respawn_guarded).get(tid) == "active_pr_resolved"


def test_refusal_is_a_terminal_hold_too(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused (blocked) card never re-enters the spawn path: the guard
    names ``active_pr_resolved`` even though nothing was completed."""
    _install_state(monkeypatch, "MERGED", [])

    with kbc.connect() as conn:
        tid = _foreign_only_card(conn)
        _tick(conn)
        assert kbd.check_respawn_guard(conn, tid) == "active_pr_resolved"
        res = _tick(conn, spawn_fn=lambda *a, **k: None)
        assert res.spawned == []


def test_dry_run_never_probes_or_mutates(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _install_state(monkeypatch, "MERGED", calls)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn)
        before = _events(conn, tid)

        res = _tick(conn, dry_run=True)

        assert calls == []
        assert tid not in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded).get(tid) == "active_pr"
        assert _status(conn, tid) == "ready"
        assert _events(conn, tid) == before


def test_probe_is_cached_across_ticks(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _install_state(monkeypatch, "OPEN", calls)

    with kbc.connect() as conn:
        _card_with_pr(conn)
        assert _tick(conn).spawned == []
        assert _tick(conn).spawned == []

        assert [c[0] for c in calls] == [PR]


def test_guarded_event_is_written_once_not_per_tick(kanban_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """D6: the DB diagnostic is deduped; the in-memory bucket still reports."""
    calls: list = []
    _install_state(monkeypatch, "CLOSED", calls)

    with kbc.connect() as conn:
        tid = _card_with_pr(conn)
        first = _tick(conn)
        second = _tick(conn)

        assert dict(first.respawn_guarded).get(tid) == "active_pr"
        assert dict(second.respawn_guarded).get(tid) == "active_pr"
        assert len(_events(conn, tid, "respawn_guarded")) == 1


def test_pr_merge_state_maps_github_answer_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """D1: the evidence read returns only known states; anything else is UNKNOWN."""
    seen: dict = {}

    def _fake_api(endpoint, *, query=None, paginate=False, profile_home=None):
        seen.update(endpoint=endpoint, query=query, profile_home=profile_home)
        return {"data": {"repository": {"pullRequest": {
            "state": "MERGED", "mergedAt": "2026-11-23T12:00:00Z",
            "mergeCommit": {"oid": "a" * 40},
        }}}}

    monkeypatch.setattr(kpa, "_assignee_profile_home", lambda assignee: "/profile/home")
    monkeypatch.setattr(kpa, "_api", _fake_api)

    assert kpa.pr_merge_state(PR, assignee="dev") == "MERGED"
    assert seen["endpoint"] == "graphql"
    assert "mergeCommit" in seen["query"] and "example" in seen["query"]
    assert seen["profile_home"] == "/profile/home"

    monkeypatch.setattr(kpa, "_api", lambda *a, **k: {"data": {"repository": None}})
    assert kpa.pr_merge_state(PR, assignee="dev") == "UNKNOWN"

    def _denied(*a, **k):
        raise kpa._GateAuthError("HTTP 403 on graphql")

    monkeypatch.setattr(kpa, "_api", _denied)
    assert kpa.pr_merge_state(PR, assignee="dev") == "UNKNOWN"

    assert kpa.pr_merge_state("https://github.com/example/repo/issues/44") == "UNKNOWN"


def test_pr_head_branch_maps_answer_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The identity read returns only a real branch name; anything else is None."""
    seen: dict = {}

    def _fake_api(endpoint, *, query=None, paginate=False, profile_home=None):
        seen.update(endpoint=endpoint, query=query, profile_home=profile_home)
        return {"data": {"repository": {"pullRequest": {"headRefName": "wt/card-a"}}}}

    monkeypatch.setattr(kpa, "_assignee_profile_home", lambda assignee: "/profile/home")
    monkeypatch.setattr(kpa, "_api", _fake_api)

    assert kpa.pr_head_branch(PR, assignee="dev") == "wt/card-a"
    assert seen["endpoint"] == "graphql" and "headRefName" in seen["query"]
    assert seen["profile_home"] == "/profile/home"

    monkeypatch.setattr(kpa, "_api", lambda *a, **k: {"data": {"repository": None}})
    assert kpa.pr_head_branch(PR, assignee="dev") is None

    monkeypatch.setattr(kpa, "_api", lambda *a, **k: {
        "data": {"repository": {"pullRequest": {"headRefName": None}}}})
    assert kpa.pr_head_branch(PR, assignee="dev") is None

    assert kpa.pr_head_branch("https://github.com/example/repo/issues/44") is None
