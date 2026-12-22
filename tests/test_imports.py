"""Tests for the live module graph used by the source closure."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from partspec.imports import reached_from


@pytest.mark.parametrize("error", [ImportError, RuntimeError])
def test_unreadable_owner_does_not_hide_other_imports(monkeypatch, error):
    class MissingDependency:
        def __getattribute__(self, name):
            if name == "__module__":
                raise error("optional dependency not installed")
            return super().__getattribute__(name)

    root = ModuleType("_test_model")
    helper = ModuleType("_test_helper")
    for module in (root, helper):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def make_part():
        pass

    make_part.__module__ = helper.__name__
    vars(root).update(optional=MissingDependency(), build=make_part)

    assert reached_from(frozenset({root.__name__})) == {root.__name__, helper.__name__}
