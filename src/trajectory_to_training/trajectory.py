"""The record: one agent attempt at one task, labeled by its test result."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ToolCall:
    """One tool call inside a run."""

    tool: str
    arguments: dict
    observation: str = ""
    latency_ms: float = 0.0


@dataclass(frozen=True)
class Verification:
    """The test result for a run's final code. This is the label."""

    passed: bool
    tests_passed: int
    tests_total: int

    @property
    def pass_rate(self) -> float:
        return self.tests_passed / self.tests_total if self.tests_total else 0.0


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class Trajectory:
    """One run: the prompt, the tool calls, the final code, and the test result."""

    task_id: str
    task_type: str
    prompt: str
    steps: list[ToolCall] = field(default_factory=list)
    final_code: str = ""
    verification: Verification | None = None
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0
    trajectory_id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=time.time)
    task_family: str = ""

    @property
    def passed(self) -> bool:
        return self.verification is not None and self.verification.passed

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Trajectory:
        v = d.get("verification")
        run_id = d.get("trajectory_id")
        if run_id is None:  # Legacy trajectory lines have no persisted ID.
            record = json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
            run_id = "derived-" + hashlib.sha256(record).hexdigest()
        return cls(
            task_id=d["task_id"],
            task_type=d.get("task_type", "unknown"),
            prompt=d["prompt"],
            steps=[ToolCall(**s) for s in d.get("steps", [])],
            final_code=d.get("final_code", ""),
            verification=Verification(**v) if v is not None else None,
            model=d.get("model", ""),
            prompt_tokens=d.get("prompt_tokens", 0),
            completion_tokens=d.get("completion_tokens", 0),
            total_latency_ms=d.get("total_latency_ms", 0.0),
            trajectory_id=run_id,
            task_family=d.get("task_family", ""),
            created_at=d.get("created_at", 0.0),
        )

    def code_hash(self) -> str:
        """Hash of the final code without blank lines, comment lines, or trailing spaces."""
        lines = (line.rstrip() for line in self.final_code.strip().splitlines())
        kept = "\n".join(ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))
        return hashlib.sha256(kept.encode()).hexdigest()[:16]


def save(trajectories: Iterable[Trajectory], path: str | Path) -> None:
    """Write one trajectory per line."""
    with open(path, "w", encoding="utf-8") as f:
        for t in trajectories:
            f.write(json.dumps(t.to_dict()) + "\n")


def load(path: str | Path) -> list[Trajectory]:
    """Read trajectories from a file of trajectory lines or from a Recorder log."""
    return from_jsonl(Path(path).read_bytes())


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous JSON without printing field names or values."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def from_jsonl(data: bytes, *, unique_keys: bool = False) -> list[Trajectory]:
    """Parse the same snapshot that the build fingerprints."""
    from .recorder import Recorder

    hook = unique_object if unique_keys else None
    records = [json.loads(line, object_pairs_hook=hook) for line in data.splitlines() if line.strip()]
    if any("event" in record for record in records):
        return Recorder.fold(records)
    return [Trajectory.from_dict(record) for record in records]
