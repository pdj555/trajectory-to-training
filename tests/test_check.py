"""HiddenInputs: the second check, with a reference and without one."""

from __future__ import annotations

from dataclasses import replace

import pytest

from trajectory_to_training import Trajectory, Verification, preference_rows, relabel, sft_rows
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
def test_no_clear_winner_withholds_every_pass_without_relabeling_it_as_a_failure(codes):
    runs = [run(c) for c in codes]
    check = HiddenInputs(runs, {"t": SPEC})
    report = relabel(runs, check)
    assert report.checked == 0
    assert report.flipped == {}
    assert set(report.withheld) == {t.trajectory_id for t in runs}
    assert all(t.verification is None for t in report.trajectories)
    assert all(t.passed for t in runs)
    assert list(check.abstained) == ["t"]


def test_failures_pass_through_and_missing_specs_withhold_only_uncovered_passes():
    runs = [run(WRONG, passed=False), run(WRONG, task="other"), run(RIGHT), run(ALSO_RIGHT)]
    report = relabel(runs, HiddenInputs(runs, {"t": SPEC}))
    assert report.checked == 2
    assert report.trajectories[0] is runs[0]
    assert report.withheld == {runs[1].trajectory_id: "missing spec"}
    assert [r["trajectory_id"] for r in sft_rows(report.trajectories)] == [t.trajectory_id for t in runs[2:]]
    assert report.flipped == {}


def test_a_timeout_cannot_supply_a_negative_example():
    runs = [run(RIGHT), run(ALSO_RIGHT), run("def f(x):\n    while True:\n        pass\n")]
    report = relabel(runs, HiddenInputs(runs, {"t": SPEC}, timeout=2))
    assert not preference_rows(report.trajectories)
    assert report.withheld[runs[2].trajectory_id].startswith("no outputs on hidden inputs: timed out")


def test_edited_and_unseen_runs_cannot_borrow_checked_outputs():
    t = run(RIGHT)
    check = HiddenInputs([t], {"t": Spec("f", [(3,)], RIGHT)})
    assert check(replace(t)) == (True, "")
    assert check(run(RIGHT))[0] is None
    t.final_code = WRONG
    assert check(t)[0] is None


def test_duplicate_ids_cannot_share_a_verdict():
    t = run(RIGHT)
    runs = [replace(t, final_code=WRONG), t]
    with pytest.raises(ValueError, match="unique trajectory IDs"):
        relabel(runs, HiddenInputs(runs, {"t": Spec("f", [(3,)], RIGHT)}))


@pytest.mark.parametrize("reference", ["def f(x): return 1 // x", "def f(x): return [object()]"])
def test_reference_errors_are_never_answers(reference):
    with pytest.raises(ValueError, match="reference for t"):
        HiddenInputs([run(reference)], {"t": Spec("f", SPEC.inputs, reference)})


def test_matching_exceptions_do_not_vote():
    runs = [run("def f(x): return 1 // x"), run("def f(x): return 2 // (2 * x)")]
    report = relabel(runs, HiddenInputs(runs, {"t": Spec("f", [(0,)])}))
    assert len(report.withheld) == 2


def test_error_shaped_dictionary_is_still_a_valid_return_value():
    code = "def f(x): return {'__raised__': 'ValueError'}"
    t = run(code)
    assert HiddenInputs([t], {"t": Spec("f", [(1,)], code)})(t) == (True, "")


def test_review_abstention_never_becomes_a_rejection():
    good, unknown = run(RIGHT), run(WRONG)
    report = relabel([good, unknown], lambda t: (True, "") if t is good else (None, "inconclusive"))
    assert report.withheld == {unknown.trajectory_id: "inconclusive"}
    assert not preference_rows(report.trajectories)
    assert [r["trajectory_id"] for r in sft_rows(report.trajectories)] == [good.trajectory_id]


def test_renamed_exception_handlers_cannot_create_a_second_vote():
    runs = [
        run(f"def f(x):\n    try: return int(x)\n    except ValueError as {name}: return 0")
        for name in ("err", "exc")
    ]
    check = HiddenInputs(runs, {"t": Spec("f", [("3",), ("none",)])})
    assert set(relabel(runs, check).withheld) == {r.trajectory_id for r in runs}


def test_require_reference_skips_uncovered_programs(monkeypatch):
    runs = [run(RIGHT, "missing"), run(ALSO_RIGHT, "empty"), run(WRONG, "vote")]

    def unexpected_call(*args):
        pytest.fail("uncovered code should not run")

    monkeypatch.setattr("trajectory_to_training.check.call", unexpected_call)
    check = HiddenInputs(runs, {"empty": Spec("f", [], RIGHT), "vote": SPEC}, require_reference=True)
    assert check.abstained == {"missing": "missing spec", "empty": "no hidden inputs", "vote": "no reference"}
    assert len(relabel(runs, check).withheld) == 3
