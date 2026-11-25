"""The public API imports without torch."""
import importlib.abc
import sys

import pytest

PUBLIC_API = ["fit_predictor", "counterfactual", "hindsight_plan", "diagnose"]


def _is_torch(name: str) -> bool:
    return name == "torch" or name.startswith("torch.")


def _is_hindsight(name: str) -> bool:
    return name == "hindsight" or name.startswith("hindsight.")


class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if _is_torch(name):
            raise ImportError("torch is blocked in this test")
        return None


@pytest.fixture
def hindsight_without_torch():
    saved = {k: v for k, v in sys.modules.items() if _is_torch(k) or _is_hindsight(k)}
    for name in saved:
        del sys.modules[name]
    blocker = _BlockTorch()
    sys.meta_path.insert(0, blocker)
    try:
        yield __import__("hindsight")
    finally:
        sys.meta_path.remove(blocker)
        for name in [k for k in sys.modules if _is_torch(k) or _is_hindsight(k)]:
            del sys.modules[name]
        sys.modules.update(saved)


def test_public_api_imports_without_torch(hindsight_without_torch):
    hindsight = hindsight_without_torch
    assert hindsight.__all__ == PUBLIC_API
    for name in PUBLIC_API:
        assert callable(getattr(hindsight, name)), name
    assert hindsight.__version__ == "0.0.1"
    assert not any(_is_torch(k) for k in sys.modules)


def test_public_functions_carry_their_contracts(hindsight_without_torch):
    hindsight = hindsight_without_torch
    for name in PUBLIC_API:
        assert getattr(hindsight, name).__doc__, name
