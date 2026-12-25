"""Fixture registration for hermetic-seal fixtures living in this package.

``tests/_fixtures/`` holds the heavy autouse fixtures imported by the root
conftest; a FIXTURE consumed by an ordinary test module registers through a
conftest, not through an import in the test module (an import named after the
fixture trips the health ratchet: the same-named test parameter is, to ruff, a
redefinition).
"""
from tests._fixtures.kanban_seal import sealed_kanban as _sealed_kanban

sealed_kanban = _sealed_kanban  # registers the fixture for this subtree
