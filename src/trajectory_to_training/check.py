"""A second check on passing runs before they become training data.

Only an explicit pass keeps the original label. A disagreement is a failure.
An abstention is unlabeled so it cannot become either side of a preference pair.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .dedup import structural_key
from .sandbox import Outputs, call, same
from .trajectory import Trajectory, Verification

Check = Callable[[Trajectory], tuple[bool | None, str]]


@dataclass
class Relabeled:
    trajectories: list[Trajectory]
    checked: int = 0  # passes with a definite verdict
    flipped: dict[str, str] = field(default_factory=dict)  # trajectory id -> reason
    withheld: dict[str, str] = field(default_factory=dict)  # trajectory id -> reason
    sources: dict[str, str] = field(default_factory=dict)  # decided passes only


def relabel(runs: list[Trajectory], check: Check) -> Relabeled:
    """Apply (True, reason), (False, reason) or (None, reason) to each pass.

    Runs without a decision lose their label in the returned batch only. Requiring a
    reference also withholds recorded failures, which never receive a second check.
    Exceptions propagate so a broken reviewer stops the build before export.
    """
    if len({t.trajectory_id for t in runs}) != len(runs):
        raise ValueError("second check requires unique trajectory IDs")
    report = Relabeled(trajectories=[])
    hidden = check if isinstance(check, HiddenInputs) else None
    keep_failures = hidden is None or not hidden.require_reference
    for t in runs:
        v = t.verification
        if v is None or (not v.passed and keep_failures):
            report.trajectories.append(t)
            continue
        result = check(t) if v.passed else (None, "recorded failure without a reference check")
        if not isinstance(result, tuple) or len(result) != 2 or not isinstance(result[1], str):
            raise TypeError("a check must return a (verdict, reason) tuple with a string reason")
        ok, reason = result
        if type(ok) is not bool:
            report.withheld[t.trajectory_id] = reason if ok is None else "invalid check verdict"
            report.trajectories.append(replace(t, verification=None))
            continue
        report.checked += 1
        report.sources[t.trajectory_id] = hidden._source(t) if hidden else "custom"
        if ok:
            report.trajectories.append(t)
            continue
        report.flipped[t.trajectory_id] = reason
        failed = Verification(passed=False, tests_passed=v.tests_passed, tests_total=v.tests_total)
        report.trajectories.append(replace(t, verification=failed))
    return report


@dataclass(frozen=True)
class Spec:
    """The function to call, its review inputs and an optional reference implementation."""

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
    winning group fail. A missing spec, empty inputs or no winner leaves the task
    in ``abstained``. Its passes are withheld by ``relabel``. With ``require_reference``,
    skip voting and withhold any run without a usable reference comparison.
    """

    def __init__(
        self,
        runs: list[Trajectory],
        specs: dict[str, Spec],
        *,
        min_votes: int = 2,
        timeout: float = 30.0,
        require_reference: bool = False,
    ) -> None:
        self.require_reference = require_reference
        self.abstained: dict[str, str] = {}  # task id -> why
        # Bind cached outputs to the exact task and code, even if a caller edits a run.
        self._got: dict[tuple[str, str, str], Outputs] = {}
        self._want: dict[str, tuple[list, int | None]] = {}  # outputs and vote count (None for reference)

        by_task: dict[str, list[Trajectory]] = defaultdict(list)
        for t in runs:
            if t.passed:
                by_task[t.task_id].append(t)
        for task_id, group in by_task.items():
            spec = specs.get(task_id)
            if spec is None or not spec.inputs:
                self.abstained[task_id] = "missing spec" if spec is None else "no hidden inputs"
                continue
            if require_reference and spec.reference is None:
                self.abstained[task_id] = "no reference"
                continue
            for t in group:
                self._got[t.trajectory_id, t.task_id, t.final_code] = call(
                    t.final_code, spec.name, spec.inputs, timeout
                )
            if spec.reference is not None:
                ref = call(spec.reference, spec.name, spec.inputs, timeout)
                if ref.values is None or ref.error:
                    raise ValueError(f"the reference for {task_id} failed: {ref.error}")
                self._want[task_id] = (ref.values, None)
            else:
                self._vote(task_id, group, min_votes)

    def _vote(self, task_id: str, group: list[Trajectory], min_votes: int) -> None:
        voters: dict[str, set[str]] = defaultdict(set)  # outputs -> distinct programs
        values: dict[str, list] = {}
        for t in group:
            got = self._got[t.trajectory_id, t.task_id, t.final_code]
            if got.values is not None and not got.error:
                sig = json.dumps(got.values, sort_keys=True)
                voters[sig].add(structural_key(t))
                values[sig] = got.values
        ranked = sorted(voters, key=lambda s: len(voters[s]), reverse=True)
        top = len(voters[ranked[0]]) if ranked else 0
        if top < min_votes or (len(ranked) > 1 and len(voters[ranked[1]]) == top):
            self.abstained[task_id] = (
                f"no group of agreeing programs with {min_votes}+ votes and a clear lead"
            )
            return
        self._want[task_id] = (values[ranked[0]], top)

    def _source(self, t: Trajectory) -> str:
        """Source of a definite verdict, without returning candidate diagnostics."""
        if self._got[t.trajectory_id, t.task_id, t.final_code].error:
            return "candidate_error"
        return "reference" if self._want[t.task_id][1] is None else "vote"

    def __call__(self, t: Trajectory) -> tuple[bool | None, str]:
        if t.task_id not in self._want:
            return None, self.abstained.get(t.task_id, "task was not checked")
        got = self._got.get((t.trajectory_id, t.task_id, t.final_code))
        if got is None:
            return None, "this run was not checked"
        if got.values is None:
            return None, f"no outputs on hidden inputs: {got.error}"
        if got.error:
            return (None if self.require_reference else False), got.error
        want, votes = self._want[t.task_id]
        wrong = sum(not same(g, w) for g, w in zip(got.values, want, strict=True))
        if wrong:
            source = "the reference" if votes is None else f"{votes} agreeing programs"
            return False, f"disagrees with {source} on {wrong} of {len(want)} hidden inputs"
        return True, ""
