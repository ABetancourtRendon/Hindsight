"""The public API keeps the names and defaults of the product spec."""
import inspect

import pytest

import hindsight

EMPTY = inspect.Parameter.empty
SPEC = {
    "fit_predictor": [
        ("env", EMPTY),
        ("encoder", "dinov2-s"),
        ("n_episodes", 8000),
        ("context_frames", 1),
        ("seed", 0),
    ],
    "counterfactual": [
        ("predictor", EMPTY),
        ("transition", EMPTY),
        ("alt_action", EMPTY),
        ("mode", "readout"),
    ],
    "hindsight_plan": [
        ("predictor", EMPTY),
        ("transition", EMPTY),
        ("goal", EMPTY),
        ("n_iters", 3),
        ("n_candidates", 64),
    ],
    "diagnose": [("env", EMPTY), ("predictor", EMPTY), ("n_events", 200)],
}


def test_exports_exactly_the_four_public_functions():
    assert hindsight.__all__ == list(SPEC)


@pytest.mark.parametrize("name", list(SPEC))
def test_signature_matches_spec(name):
    params = list(inspect.signature(getattr(hindsight, name)).parameters.values())
    assert [(p.name, p.default) for p in params] == SPEC[name]
    assert all(
        p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) for p in params
    )
