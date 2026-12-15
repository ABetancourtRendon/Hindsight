"""The cardinal rule: counterfactual ground truth is evaluation-only.

The ``disturbances`` array holds the realized disturbance of every episode.
Together with the saved source state it gives the exact outcome of any action,
so it is the counterfactual ground truth. It may be read for that ground truth
and for nothing that trains, selects a checkpoint, fits a readout or tunes.
``tests/test_predictor.py`` poisons the array on the training path; this module
scans the sources so that no other reader can appear unnoticed.
"""
from __future__ import annotations

import re
from pathlib import Path

import hindsight

ROOT = Path(hindsight.__file__).resolve().parents[1]
PACKAGE = ROOT / "hindsight"
SCRIPTS = ROOT / "scripts"
# Reading the array: by attribute, or by a dynamic lookup of the attribute by name.
READS_DISTURBANCES = (
    re.compile(r"\.disturbances\b"),
    re.compile(r"""getattr\([^)]*["']disturbances["']"""),
)


def readers(folder: Path) -> set[str]:
    """Repository-relative paths of the Python files under ``folder`` that read the array."""
    found = set()
    for path in sorted(folder.rglob("*.py")):
        text = path.read_text()
        if any(pattern.search(text) for pattern in READS_DISTURBANCES):
            found.add(path.relative_to(ROOT).as_posix())
    return found


def test_no_package_module_reads_the_disturbances_array():
    # The dataset module owns the array (it saves and loads it by field name).
    assert readers(PACKAGE) <= {"hindsight/dataset.py"}


def test_the_only_scripts_that_read_the_array_are_the_dataset_report_and_the_evaluations():
    # collect_boat.py reports the sample mean of the realized disturbances next to the
    # dataset it wrote; nothing reads that report. evaluate_counterfactual.py computes
    # the ground truth of its events. evaluate_planning.py makes the goals and scores
    # the planned actions in the simulator. analyze_counterfactual.py takes the events
    # of evaluate_counterfactual.py apart, one by one. evaluate_readout_sweep.py gets
    # the same events through analyze_counterfactual.build_events and scores every
    # readout of the capacity sweep on them, after the selection is on disk.
    assert readers(SCRIPTS) == {
        "scripts/analyze_counterfactual.py", "scripts/collect_boat.py", "scripts/evaluate_counterfactual.py",
        "scripts/evaluate_planning.py"
    }


def test_the_readout_sweep_selects_on_factual_data_only():
    # The scan above sees a direct read only. The sweep that fits and selects readouts
    # must not reach the ground truth through another script either: it builds no
    # alternative action and scores no counterfactual outcome.
    text = (SCRIPTS / "sweep_readout.py").read_text()
    for forbidden in ("disturbances", "build_events", "sample_alt_actions", "score_events", "counterfactual_r2", "oracles"):
        assert forbidden not in text
