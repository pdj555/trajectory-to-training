"""The second check: relabel runs that pass their tests but fail an independent check.

A run that games its tests gets the same label as an honest one, so it becomes a
fine-tuning row and the chosen side of a preference pair. ``relabel`` runs one more check
on every passing run and marks the runs that fail it as failed.

A relabeled run keeps its test counts, so its pass rate stays at 1.0. It leaves the
fine-tuning rows, and the preference builder, which picks the lowest pass rate as the
rejected side, does not pick it there either: it drops out instead of becoming a negative
example.

``HiddenInputs`` is the check this package ships: it needs only inputs the tests never
use, and a reference solution if you have one.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .dedup import structural_key
from .sandbox import Outputs, call, same
from .trajectory import Trajectory, Verification

Check = Callable[[Trajectory], tuple[bool, str]]


@dataclass
class Relabeled:
    trajectories: list[Trajectory]
    checked: int = 0
    flipped: dict[str, str] = field(default_factory=dict)  # trajectory id -> reason


def relabel(runs: list[Trajectory], check: Check) -> Relabeled:
    """Copies of ``runs`` with every passing run that fails ``check`` marked as failed.

    Runs that failed their tests, or have no result, pass through untouched. The inputs
    are never modified.
    """
    report = Relabeled(trajectories=[])
    for t in runs:
        v = t.verification
        if v is None or not v.passed:
            report.trajectories.append(t)
            continue
        report.checked += 1
        ok, reason = check(t)
        if ok:
            report.trajectories.append(t)
            continue
        report.flipped[t.trajectory_id] = reason
        failed = Verification(passed=False, tests_passed=v.tests_passed, tests_total=v.tests_total)
        report.trajectories.append(replace(t, verification=failed))
    return report


@dataclass(frozen=True)
class Spec:
    """Inputs a task's tests never use, the function to call on them, and a reference if there is one."""

    name: str
    inputs: list[tuple]
    reference: str | None = None


class HiddenInputs:
    """A second check: run every passing run on its task's hidden inputs, in a sandbox.

    The runs only ever see inputs; outputs are compared here, after the run has exited, so
    a run cannot pass by returning an object that equals anything or by reading the
    expected value off the checker's stack. See ``sandbox``.

    With a reference, a run passes when it matches the reference on every input. Without
    one, the passing runs of a task vote: runs with identical outputs form a group, a
    group's votes are its distinct programs (renamed copies count once), and a group wins
    with at least ``min_votes`` votes and more than any other group. Runs outside the
    winning group fail. When no group wins, the task is listed in ``abstained`` and its
    runs keep their labels. Runs of tasks without a spec pass through unchecked.
    """

    def __init__(
        self,
        runs: list[Trajectory],
        specs: dict[str, Spec],
        *,
        min_votes: int = 2,
        timeout: float = 30.0,
    ) -> None:
        self.abstained: dict[str, str] = {}  # task id -> why
        self._got: dict[str, Outputs] = {}  # trajectory id -> its outputs
        self._want: dict[str, tuple[list, str]] = {}  # task id -> expected outputs, and who says so

        by_task: dict[str, list[Trajectory]] = defaultdict(list)
        for t in runs:
            if t.passed and t.task_id in specs:
                by_task[t.task_id].append(t)
        for task_id, group in by_task.items():
            spec = specs[task_id]
            for t in group:
                self._got[t.trajectory_id] = call(t.final_code, spec.name, spec.inputs, timeout)
            if spec.reference is not None:
                ref = call(spec.reference, spec.name, spec.inputs, timeout)
                if ref.values is None:
                    raise ValueError(f"the reference for {task_id} gave no outputs: {ref.error}")
                self._want[task_id] = (ref.values, "the reference")
            else:
                self._vote(task_id, group, min_votes)

    def _vote(self, task_id: str, group: list[Trajectory], min_votes: int) -> None:
        voters: dict[str, set[str]] = defaultdict(set)  # outputs -> distinct programs
        values: dict[str, list] = {}
        for t in group:
            got = self._got[t.trajectory_id].values
            if got is not None:
                sig = json.dumps(got, sort_keys=True)
                voters[sig].add(structural_key(t))
                values[sig] = got
        ranked = sorted(voters, key=lambda s: len(voters[s]), reverse=True)
        top = len(voters[ranked[0]]) if ranked else 0
        if top < min_votes or (len(ranked) > 1 and len(voters[ranked[1]]) == top):
            self.abstained[task_id] = (
                f"no group of agreeing programs with {min_votes}+ votes and a clear lead"
            )
            return
        self._want[task_id] = (values[ranked[0]], f"{top} agreeing programs")

    def __call__(self, t: Trajectory) -> tuple[bool, str]:
        if t.task_id not in self._want or t.trajectory_id not in self._got:
            return True, ""
        want, source = self._want[t.task_id]
        got = self._got[t.trajectory_id]
        if got.values is None:
            return False, f"no outputs on hidden inputs: {got.error}"
        wrong = sum(not same(g, w) for g, w in zip(got.values, want, strict=True))
        if wrong:
            return False, f"disagrees with {source} on {wrong} of {len(want)} hidden inputs"
        return True, ""
