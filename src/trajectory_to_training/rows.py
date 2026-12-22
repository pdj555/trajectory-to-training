"""Training rows, in the conversational formats TRL's SFTTrainer and DPOTrainer read.

Fine-tuning rows are prompt and completion:
    {"prompt": [{"role": "user", ...}], "completion": [{"role": "assistant", ...}], ...}
Preference rows add the rejected side:
    {"prompt": [...], "chosen": [{"role": "assistant", ...}], "rejected": [...], ...}
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

from .dedup import structural_key
from .families import families, validation_tasks
from .trajectory import Trajectory


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def _assistant(text: str) -> list[dict]:
    return [{"role": "assistant", "content": text}]


def _trace(t: Trajectory) -> str:
    lines = []
    for i, step in enumerate(t.steps, 1):
        args = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items())
        obs = " ".join(step.observation.split())
        lines += [f"[step {i}] {step.tool}({args})", f"  -> {obs[:300]}{'...' if len(obs) > 300 else ''}"]
    return "\n".join([*lines, "", "Final code:", t.final_code])


def _metadata(t: Trajectory, *others: Trajectory) -> dict:
    # Fingerprint the final program before rendering a trace. Never export AST literals.
    return {
        "task_id": t.task_id,
        "task_type": t.task_type,
        "task_family": t.task_family or t.task_id,
        "template_ids": [sha256(structural_key(run).encode()).hexdigest() for run in (t, *others)],
    }


def sft_row(t: Trajectory, include_trace: bool = False) -> dict:
    """One fine-tuning row. The completion is the final code, or the steps then the code."""
    return {
        "prompt": _user(t.prompt),
        "completion": _assistant(_trace(t) if include_trace else t.final_code),
        **_metadata(t),
        "trajectory_id": t.trajectory_id,
    }


def sft_rows(runs: Iterable[Trajectory], include_trace: bool = False) -> list[dict]:
    """Fine-tuning rows from the runs marked as passing. Failed and unlabeled runs are skipped."""
    return [sft_row(t, include_trace) for t in runs if t.passed]


def preference_rows(runs: Iterable[Trajectory]) -> list[dict]:
    """At most one pair per task with a pass and a failure.

    Chosen: the passing run with the highest pass rate, then the fewest steps.
    Rejected: the failing run with the lowest pass rate, then the most steps.
    """
    by_task: dict[str, list[Trajectory]] = defaultdict(list)
    for t in runs:
        if t.verification is not None:
            by_task[t.task_id].append(t)

    rows = []
    for group in by_task.values():
        passes = sorted((t for t in group if t.passed), key=lambda t: (-_rate(t), len(t.steps)))
        fails = sorted((t for t in group if not t.passed), key=lambda t: (_rate(t), -len(t.steps)))
        if not passes or not fails:
            continue
        chosen, rejected = passes[0], fails[0]
        rows.append(
            {
                "prompt": _user(chosen.prompt),
                "chosen": _assistant(chosen.final_code),
                "rejected": _assistant(rejected.final_code),
                **_metadata(chosen, rejected),
                "chosen_id": chosen.trajectory_id,
                "rejected_id": rejected.trajectory_id,
            }
        )
    return rows


def _rate(t: Trajectory) -> float:
    return t.verification.pass_rate if t.verification else 0.0


def split(
    rows: list[dict], val_fraction: float = 0.2, seed: int = 42, key: str = "task_id"
) -> tuple[list[dict], list[dict]]:
    """Split generated rows together. A custom key adds a grouping constraint."""
    val = validation_tasks(rows, families(rows, key), val_fraction, seed)
    return [r for r in rows if r["task_id"] not in val], [r for r in rows if r["task_id"] in val]


def write_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    """Write rows, one per line. Returns how many."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            n += 1
    return n
