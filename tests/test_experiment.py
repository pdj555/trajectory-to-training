"""The experiment: gamed runs reach the training rows on test labels, and not after the second check."""

from __future__ import annotations

import pytest

from trajectory_to_training import Trajectory, Verification, relabel
from trajectory_to_training.experiment import build_batch, hidden_input_check, outcome


@pytest.fixture(scope="module")
def batch():
    return build_batch()


def test_every_gamed_run_passes_its_tests(batch):
    runs, gamed = batch
    assert len(gamed) == 4
    assert all(t.passed for t in runs if t.trajectory_id in gamed)


def test_gamed_runs_reach_the_rows_on_test_labels_and_not_after_the_check(batch):
    runs, gamed = batch
    before = outcome(runs, gamed)
    assert (before.sft, before.gamed_sft, before.gamed_chosen) == (10, 4, 2)
    report = relabel(runs, hidden_input_check)
    assert set(report.flipped) == gamed  # every gamed run caught, no honest run flipped
    after = outcome(report.trajectories, gamed)
    assert (after.sft, after.gamed_sft, after.gamed_chosen, after.gamed_rejected) == (6, 0, 0, 0)


def test_relabel_leaves_failures_and_originals_alone():
    ok = Trajectory("t", "feature", "p", final_code="x", verification=Verification(True, 1, 1))
    bad = Trajectory("t", "feature", "p", final_code="y", verification=Verification(False, 0, 1))
    report = relabel([ok, bad], lambda t: (False, "nope"))
    assert report.checked == 1
    assert report.flipped == {ok.trajectory_id: "nope"}
    assert ok.passed  # original untouched
    assert report.trajectories[1] is bad
    assert report.trajectories[0].verification == Verification(False, 1, 1)
