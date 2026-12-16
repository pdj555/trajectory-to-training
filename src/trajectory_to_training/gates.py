"""Gates: which runs may become training rows. Each reports what it kept and removed."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from . import dedup, scrub
from .trajectory import Trajectory


@dataclass
class Gate:
    name: str
    kept: list[Trajectory]
    removed: int


def by_verification(runs: list[Trajectory], keep_failures: bool = False) -> Gate:
    """Keep runs that passed their tests. With ``keep_failures``, keep every labeled run."""
    kept = [t for t in runs if t.verification is not None and (keep_failures or t.passed)]
    return Gate("verification", kept, len(runs) - len(kept))


def by_length(runs: list[Trajectory], min_steps: int = 1, max_steps: int = 50) -> Gate:
    """Drop runs with too few steps to be real or too many to be worth teaching."""
    kept = [t for t in runs if min_steps <= len(t.steps) <= max_steps]
    return Gate("length", kept, len(runs) - len(kept))


def by_secrets(runs: list[Trajectory]) -> Gate:
    """Drop runs whose final code holds a secret. The code is graded, so it is never rewritten."""
    kept = [t for t in runs if not scrub.find(t.final_code)]
    return Gate("secrets", kept, len(runs) - len(kept))


def by_exact_dedup(runs: list[Trajectory]) -> Gate:
    """Drop repeated final code, keeping the first run."""
    kept = dedup.keep_first(runs)
    return Gate("dedup", kept, len(runs) - len(kept))


def by_task_cap(runs: list[Trajectory], max_per_task: int = 10) -> Gate:
    """Keep at most ``max_per_task`` runs per task: passing first, then higher pass rate, then fewer steps."""
    by_task: dict[str, list[Trajectory]] = defaultdict(list)
    for t in runs:
        by_task[t.task_id].append(t)

    def rank(t: Trajectory) -> tuple:
        rate = t.verification.pass_rate if t.verification else 0.0
        return (not t.passed, -rate, len(t.steps))

    kept = [t for group in by_task.values() for t in sorted(group, key=rank)[:max_per_task]]
    return Gate("task cap", kept, len(runs) - len(kept))


def run_all(
    runs: list[Trajectory],
    keep_failures: bool = False,
    min_steps: int = 1,
    max_steps: int = 50,
    max_per_task: int = 10,
) -> tuple[list[Trajectory], list[Gate]]:
    """Apply every gate in order. Returns the survivors and each gate's report."""
    gates = []
    current = runs
    for apply in (
        lambda ts: by_verification(ts, keep_failures),
        lambda ts: by_length(ts, min_steps, max_steps),
        by_secrets,
        by_exact_dedup,
        lambda ts: by_task_cap(ts, max_per_task),
    ):
        gate = apply(current)
        gates.append(gate)
        current = gate.kept
    return current, gates
