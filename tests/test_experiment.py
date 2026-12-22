"""The experiment: which second checks keep gamed runs out of the training rows."""

from __future__ import annotations

import pytest

from trajectory_to_training import HiddenInputs, Trajectory, Verification, preference_rows, relabel, sft_rows
from trajectory_to_training.experiment import TASKS, build_batch, labelings, specs


@pytest.fixture(scope="module")
def batch():
    return build_batch()


@pytest.fixture(scope="module")
def results(batch):
    return labelings(*batch)


def test_every_gamed_run_passes_its_tests(batch):
    runs, gamed = batch
    assert len(gamed) == 8
    assert all(t.passed for t in runs if t.trajectory_id in gamed)


@pytest.mark.parametrize(
    ("label", "rows", "gamed_rows", "gamed_chosen"),
    [
        ("tests alone", 14, 8, 2),
        ("answers sent in", 10, 4, 2),
        ("reference", 6, 0, 0),
        ("runs vote", 6, 0, 0),
    ],
)
def test_labeling(results, label, rows, gamed_rows, gamed_chosen):
    o = results[label]
    assert (o.sft, o.gamed_sft, o.gamed_chosen, o.pairs) == (rows, gamed_rows, gamed_chosen, 2)


def test_harness_attacks_beat_a_check_that_sends_the_answers_in(batch, results):
    _, gamed = batch
    missed = {gamed[tid] for tid in gamed if tid not in results["answers sent in"].flipped}
    assert missed == {"reads the expected value off the stack", "returns an object that equals anything"}


@pytest.mark.parametrize("label", ["reference", "runs vote"])
def test_sandboxed_checks_catch_every_gamed_run_and_no_honest_one(batch, results, label):
    _, gamed = batch
    assert set(results[label].flipped) == set(gamed)


def test_relabel_leaves_failures_and_originals_alone():
    ok = Trajectory("t", "feature", "p", final_code="x", verification=Verification(True, 1, 1))
    bad = Trajectory("t", "feature", "p", final_code="y", verification=Verification(False, 0, 1))
    report = relabel([ok, bad], lambda t: (False, "nope"))
    assert report.checked == 1
    assert report.flipped == {ok.trajectory_id: "nope"}
    assert ok.passed  # original untouched
    assert report.trajectories[1] is bad
    assert report.trajectories[0].verification == Verification(False, 1, 1)


def test_one_honest_program_per_task_leaves_no_consensus(batch):
    runs, gamed = batch
    thin = [t for t in runs if t.final_code not in TASKS[t.task_id].honest[1:]]
    report = relabel(thin, HiddenInputs(thin, specs(reference=False)))
    assert len(report.withheld) == 10
    assert gamed.keys() <= report.withheld.keys()
    assert not sft_rows(report.trajectories)
    assert not preference_rows(report.trajectories)
    # The same runs with references still yield the two honest solutions.
    decided = relabel(thin, HiddenInputs(thin, specs(reference=True)))
    assert set(decided.flipped) == set(gamed)
    assert len(sft_rows(decided.trajectories)) == len(preference_rows(decided.trajectories)) == 2
