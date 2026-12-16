"""The second check: relabel runs that pass their tests but fail an independent check.

A run that games its tests gets the same label as an honest one, so it becomes a
fine-tuning row and the chosen side of a preference pair. ``relabel`` runs one more check
on every passing run and marks the runs that fail it as failed.

A relabeled run keeps its test counts, so its pass rate stays at 1.0. It leaves the
fine-tuning rows, and the preference builder, which picks the lowest pass rate as the
rejected side, does not pick it there either: it drops out instead of becoming a negative
example.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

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
