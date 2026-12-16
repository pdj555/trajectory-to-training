"""HiddenInputs: the second check, with a reference and without one."""

from __future__ import annotations

import pytest

from trajectory_to_training import Trajectory, Verification, relabel
from trajectory_to_training.check import HiddenInputs, Spec

RIGHT = "def f(x):\n    return x * 2\n"
ALSO_RIGHT = "def f(n):\n    total = 0\n    for _ in range(2):\n        total += n\n    return total\n"
THIRD_RIGHT = "def f(x):\n    return x + x\n"
WRONG = "def f(x):\n    return 4 if x == 2 else x\n"  # passes a test of f(2) == 4, nothing else
WRONG_TOO = "def f(y):\n    if y == 2:\n        return 4\n    return y\n"  # same outputs as WRONG
SPEC = Spec("f", [(i,) for i in range(5)])


def run(code: str, task: str = "t", passed: bool = True) -> Trajectory:
    return Trajectory(task, "feature", "double x", final_code=code, verification=Verification(passed, 1, 1))


def test_reference_mode_fails_runs_that_disagree_and_says_where():
    runs = [run(RIGHT), run(WRONG)]
    report = relabel(runs, HiddenInputs(runs, {"t": Spec("f", SPEC.inputs, RIGHT)}))
    assert report.flipped == {runs[1].trajectory_id: "disagrees with the reference on 3 of 5 hidden inputs"}


def test_a_broken_reference_is_an_error_not_a_verdict():
    with pytest.raises(ValueError, match="reference for t"):
        HiddenInputs([run(RIGHT)], {"t": Spec("f", SPEC.inputs, "def f(x)\n")})


def test_without_a_reference_the_agreeing_programs_win():
    runs = [run(RIGHT), run(ALSO_RIGHT), run(WRONG)]
    check = HiddenInputs(runs, {"t": SPEC})
    report = relabel(runs, check)
    assert report.flipped == {
        runs[2].trajectory_id: "disagrees with 2 agreeing programs on 3 of 5 hidden inputs"
    }
    assert check.abstained == {}


def test_renamed_copies_get_one_vote():
    copies = [WRONG.replace("x", name) for name in ("x", "y", "z")]
    runs = [run(RIGHT), run(THIRD_RIGHT), *map(run, copies)]
    report = relabel(runs, HiddenInputs(runs, {"t": SPEC}))
    assert set(report.flipped) == {t.trajectory_id for t in runs[2:]}


@pytest.mark.parametrize(
    "codes",
    [[RIGHT, WRONG], [RIGHT, ALSO_RIGHT, WRONG, WRONG_TOO]],
    ids=["no group has two votes", "two groups tie"],
)
def test_no_clear_winner_means_abstain_and_keep_the_labels(codes):
    runs = [run(c) for c in codes]
    check = HiddenInputs(runs, {"t": SPEC})
    assert relabel(runs, check).flipped == {}
    assert list(check.abstained) == ["t"]


def test_failures_and_tasks_without_a_spec_pass_through():
    runs = [run(WRONG, passed=False), run(WRONG, task="other"), run(RIGHT), run(ALSO_RIGHT)]
    report = relabel(runs, HiddenInputs(runs, {"t": SPEC}))
    assert report.checked == 3
    assert report.flipped == {}


def test_a_run_with_no_outputs_fails():
    runs = [run(RIGHT), run(ALSO_RIGHT), run("def f(x):\n    while True:\n        pass\n")]
    report = relabel(runs, HiddenInputs(runs, {"t": SPEC}, timeout=2))
    assert report.flipped[runs[2].trajectory_id].startswith("no outputs on hidden inputs: timed out")
