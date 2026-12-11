"""Dispatch caps are resolved LIVE from config each tick, not snapshotted at
boot.

Carrier proof, re-rolled at the v1.0.2 cutover onto the native seam. The
pre-1.0.2 carrier build resolved the caps through
``gateway.kanban_watchers_dispatcher._resolve_dispatch_limits`` (carrier
patch 0009); v1.0.2 absorbs that behaviour natively as ``_live_caps`` +
``_KanbanDispatcher.refresh_caps``, wired into every tick of
``GatewayKanbanWatchersMixin._kanban_dispatcher_watcher``
(gateway/kanban_watchers.py). The native contract is stricter than 0009's:
an untrusted read RAISES ``_UntrustedCapRead`` and the last-good caps keep
serving (fail-closed), instead of degrading bad values to ``None`` or
passing a raw ``max_spawn`` through. These tests drive the real loader
against a real config.yaml and pin: a caps edit applies on the next tick
with no restart, each call re-reads (no cache), and an untrusted read never
moves the caps.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.config import load_config


def _write(cfg_path, text):
    cfg_path.write_text(text, encoding="utf-8")
    st = os.stat(cfg_path)
    os.utime(cfg_path, (st.st_atime, st.st_mtime + 5))  # loaders may cache by mtime


def _home(tmp_path, monkeypatch, text):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg_path = home / "config.yaml"
    cfg_path.write_text(text, encoding="utf-8")
    return cfg_path


def test_reads_live_values_from_config(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch,
          "kanban:\n  max_in_progress: 3\n  max_in_progress_per_profile: 2\n  max_spawn: 4\n")
    caps = kwd._live_caps(load_config)
    assert caps == {"max_spawn": 4, "max_in_progress": 3, "max_in_progress_per_profile": 2}


def test_absent_keys_return_to_unset_meaning_not_error(tmp_path, monkeypatch):
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 3\n")
    caps = kwd._live_caps(load_config)
    assert caps["max_in_progress"] == 3  # the present cap resolves normally

    # Drop every cap key: absent keys return to their boot meaning, no error.
    _write(cfg_path, "kanban:\n  dispatch_interval_seconds: 60\n")
    caps = kwd._live_caps(load_config)
    assert caps["max_spawn"] is None
    assert caps["max_in_progress_per_profile"] is None
    # max_in_progress's boot meaning is the memory-derived default (the
    # shared resolver's answer for "unset") — never an error, never a stale 3.
    assert caps["max_in_progress"] == kbd.resolve_max_in_progress(None)


def test_refreshes_on_each_call_not_cached(tmp_path, monkeypatch):
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 8\n  max_spawn: 1\n")
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)
    assert settings.max_in_progress == 8

    # The value changes between calls — the real config changed on disk;
    # every refresh must reflect it without a gateway restart.
    _write(cfg_path, "kanban:\n  max_in_progress: 2\n  max_spawn: 1\n")
    dispatcher.refresh_caps(load_config)
    assert settings.max_in_progress == 2

    _write(cfg_path, "kanban:\n  max_in_progress: 12\n  max_spawn: 3\n")
    dispatcher.refresh_caps(load_config)
    assert (settings.max_in_progress, settings.max_spawn) == (12, 3)


def test_untrusted_read_is_rejected_and_current_caps_keep_serving(tmp_path, monkeypatch):
    cfg_path = _home(tmp_path, monkeypatch, "kanban:\n  max_in_progress: 3\n  max_spawn: 1\n")
    settings = kwd._resolve_dispatcher_settings(load_config().get("kanban", {}), kb)
    dispatcher = kwd._KanbanDispatcher(MagicMock(), settings)

    # The 0009-era lenient contract passed ``max_spawn: many`` through raw and
    # degraded bad values to None. The native seam refuses to guess:
    _write(cfg_path, "kanban:\n  max_in_progress: 3\n  max_spawn: many\n")
    with pytest.raises(kwd._UntrustedCapRead):
        kwd._live_caps(load_config)

    dispatcher.refresh_caps(load_config)
    assert (settings.max_in_progress, settings.max_spawn) == (3, 1)
