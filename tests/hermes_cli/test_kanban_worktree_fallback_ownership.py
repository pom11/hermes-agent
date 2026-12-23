"""Owning-repo resolution + named refusal in the worktree workspace fallback.

Security finding (reviewer 2026-12-24): when the requested path is an existing
linked worktree checked out on ANOTHER task's branch, the fallback resolved
the "owning" repo by walking filesystem parents (``--show-toplevel`` from
``path.parent``). An out-of-tree worktree (the 0012 anchor) sits outside every
repo, so the walk found nothing and the resolver fell through to a LEGACY
reuse — handing this task the other task's directory AND branch. A worktree
nested next to a foreign repo resolved the fallback anchor onto THAT repo —
materializing this task's worktree from the wrong repository entirely.

Law under test: the owning repo of an existing checkout is resolved via
``git rev-parse --path-format=absolute --git-common-dir``, which is correct
wherever the worktree lives; and when the task's branch doesn't match the
checkout's and no per-task worktree can be materialized, the resolver
REFUSES, naming the task, both branches and the path — never silently reuses.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    )


def _make_repo(tmp_path: Path, name: str = "repo", marker: str = "base") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True, capture_output=True, text=True,
    )
    (repo / "README.md").write_text(marker + "\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


def _add_worktree(repo: Path, target: Path, branch: str) -> Path:
    _git(repo, "worktree", "add", str(target), "-b", branch, "HEAD")
    return target


def _current_branch(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "branch", "--show-current"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def _request_path(conn, tid: str, workspace_path: Path):
    """Point an existing task's row at ``workspace_path`` verbatim (what
    decompose children used to inherit from a shared root)."""
    conn.execute(
        "UPDATE tasks SET workspace_path = ? WHERE id = ?",
        (str(workspace_path), tid),
    )
    conn.commit()
    return kb.get_task(conn, tid)


def test_correct_task_attaches_its_own_worktree(kanban_home, tmp_path):
    """The owning task's own branch at the requested path still attaches."""
    repo = _make_repo(tmp_path)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="owner", workspace_kind="worktree")
    own = _add_worktree(repo, repo / ".worktrees" / tid, f"wt/{tid}")
    with kbc.connect() as conn:
        task = _request_path(conn, tid, own)

    workspace, branch = kbw._resolve_worktree_workspace(task)
    assert workspace == own.resolve()
    assert branch == f"wt/{tid}"


def test_cross_task_reuse_on_canonical_path_refuses_named(kanban_home, tmp_path):
    """A foreign-branch checkout squatting THIS task's canonical worktree path
    is refused by name — the old code's 'occupied path IS this task's own
    canonical worktree' branch reused it on the squatter's branch."""
    repo = _make_repo(tmp_path)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="squatted", workspace_kind="worktree")
    canonical = repo / ".worktrees" / tid
    squatter = _add_worktree(repo, canonical, "wt/predecessor")

    with kbc.connect() as conn:
        task = _request_path(conn, tid, canonical)

    with pytest.raises(RuntimeError) as exc:
        kbw._resolve_worktree_workspace(task)
    msg = str(exc.value)
    assert tid in msg
    assert "wt/predecessor" in msg
    assert f"wt/{tid}" in msg
    # The squatter's checkout is left untouched on its own branch.
    assert _current_branch(squatter) == "wt/predecessor"


def test_out_of_tree_occupied_path_gets_own_fallback(kanban_home, tmp_path, monkeypatch):
    """0012 shape: the sibling worktree lives OUT of every repo tree, so the
    old parent walk found no repo and LEGACY-REUSED the sibling's checkout.
    The fix resolves the owner via git-common-dir and materializes this
    task's own out-of-tree worktree instead."""
    repo = _make_repo(tmp_path)
    out_root = tmp_path / "out-of-tree"
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "kanban": {
                "worktree": {
                    "out_of_tree_repos": [str(repo)],
                    "out_of_tree_root": str(out_root),
                }
            }
        },
    )
    with kbc.connect() as conn:
        a_id = kb.create_task(conn, title="sibling a", workspace_kind="worktree")
    occupied = _add_worktree(repo, out_root / repo.name / a_id, f"wt/{a_id}")

    with kbc.connect() as conn:
        b_id = kb.create_task(conn, title="sibling b", workspace_kind="worktree")
        task_b = _request_path(conn, b_id, occupied)

    workspace, branch = kbw._resolve_worktree_workspace(task_b)
    assert workspace == (out_root / repo.name / b_id).resolve()
    assert branch == f"wt/{b_id}"
    # The sibling's checkout is untouched.
    assert _current_branch(occupied) == f"wt/{a_id}"


def test_foreign_neighbour_repo_is_not_the_fallback_anchor(kanban_home, tmp_path):
    """Two repos: a worktree of repo ``alpha`` placed INSIDE repo ``beta``'s
    tree. The old parent walk resolved the fallback anchor onto beta — the
    task would have been materialized from the wrong repository. The owning
    repo is alpha (via git-common-dir), so the fallback worktree must carry
    alpha's content, not beta's."""
    alpha = _make_repo(tmp_path, name="alpha", marker="alpha")
    beta = _make_repo(tmp_path, name="beta", marker="beta")
    with kbc.connect() as conn:
        a_id = kb.create_task(conn, title="alpha owner", workspace_kind="worktree")
    occupied = _add_worktree(alpha, beta / "nest", f"wt/{a_id}")

    with kbc.connect() as conn:
        b_id = kb.create_task(conn, title="nest requester", workspace_kind="worktree")
        task_b = _request_path(conn, b_id, occupied)

    workspace, branch = kbw._resolve_worktree_workspace(task_b)
    assert workspace == (alpha / ".worktrees" / b_id).resolve()
    assert branch == f"wt/{b_id}"
    assert (workspace / "README.md").read_text(encoding="utf-8") == "alpha\n"


def test_ensure_git_worktree_refuses_foreign_branch_on_target(kanban_home, tmp_path):
    """The idempotent early-return of ``_ensure_git_worktree`` may only reuse
    a target checked out on exactly the task's branch; a foreign branch on
    the same repo is a named refusal, not a silent reuse."""
    repo = _make_repo(tmp_path)
    target = _add_worktree(repo, repo / ".worktrees" / "task", "wt/predecessor")

    with pytest.raises(RuntimeError) as exc:
        kbw._ensure_git_worktree(repo, target, "wt/mine")
    msg = str(exc.value)
    assert "wt/predecessor" in msg
    assert "wt/mine" in msg
