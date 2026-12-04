"""The one-command verification gate."""
from __future__ import annotations

import pytest

from hindsight import verify


def test_public_api_list_matches_the_three_function_contract():
    assert verify.PUBLIC_API == ["fit_predictor", "counterfactual", "hindsight_plan"]


def test_the_gate_covers_the_five_task_1_checks():
    assert [name for name, _ in verify.CHECKS] == [
        "import_without_torch",
        "encoder_smoke",
        "predictor_timing",
        "boat_rho",
        "git_hygiene",
    ]


@pytest.mark.parametrize(
    ("url", "has_credentials"),
    [
        ("https://github.com/ABetancourtRendon/Hindsight.git", False),
        ("https://x-access-token:secret@github.com/ABetancourtRendon/Hindsight.git", True),
        ("https://user@github.com/ABetancourtRendon/Hindsight.git", True),
    ],
)
def test_credentials_in_a_remote_url_are_detected(url, has_credentials):
    assert verify._remote_has_credentials(url) is has_credentials
