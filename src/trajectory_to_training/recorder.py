"""Record runs as they happen: one appended JSON line per event, scrubbed before it is written.

A harness opens a run, emits each tool call, and closes it with the final code and test
result. Every event is appended, never rewritten, so a run that crashes halfway still
leaves a readable record. ``Recorder.load`` folds a log back into trajectories.

Nothing reaches the file without passing the scrubbing gate: the prompt on open, each step
on emit, and on close the prompt and every step again, including steps appended to
``trajectory.steps`` directly instead of through ``emit``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .scrub import scrub_step, scrub_text
from .trajectory import ToolCall, Trajectory, Verification


class Recorder:
    """Append-only run log bound to one JSONL file.

    Usage:
        recorder = Recorder("runs.jsonl")
        run = recorder.open("task-1", "bugfix", "Fix the parser")
        recorder.emit(run, tool="edit", arguments={"path": "parse.py"}, observation="ok")
        recorder.close(run, final_code, Verification(True, 5, 5))
        runs = Recorder.load("runs.jsonl")
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def open(self, task_id: str, task_type: str, prompt: str, model: str = "") -> Trajectory:
        run = Trajectory(task_id=task_id, task_type=task_type, prompt=scrub_text(prompt), model=model)
        self._append(
            {
                "event": "open",
                "trajectory_id": run.trajectory_id,
                "task_id": run.task_id,
                "task_type": run.task_type,
                "prompt": run.prompt,
                "model": run.model,
                "created_at": run.created_at,
            }
        )
        return run

    def emit(
        self,
        run: Trajectory,
        step: ToolCall | None = None,
        *,
        tool: str | None = None,
        arguments: dict | None = None,
        observation: str = "",
        latency_ms: float = 0.0,
    ) -> ToolCall:
        """Record one tool call. Returns the scrubbed step that was stored."""
        if step is None:
            if tool is None:
                raise ValueError("emit needs a step or a tool name")
            step = ToolCall(tool, arguments or {}, observation, latency_ms)
        step = scrub_step(step)
        run.steps.append(step)
        self._append({"event": "step", "trajectory_id": run.trajectory_id, "step": asdict(step)})
        return step

    def close(
        self,
        run: Trajectory,
        final_code: str,
        verification: Verification,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_latency_ms: float = 0.0,
    ) -> Trajectory:
        """Finish a run and append the full scrubbed record."""
        run.prompt = scrub_text(run.prompt)
        run.steps = [scrub_step(s) for s in run.steps]
        run.final_code = final_code
        run.verification = verification
        run.prompt_tokens = prompt_tokens
        run.completion_tokens = completion_tokens
        run.total_latency_ms = total_latency_ms
        self._append({"event": "close", "trajectory_id": run.trajectory_id, "trajectory": run.to_dict()})
        return run

    @staticmethod
    def load(path: str | Path) -> list[Trajectory]:
        """Fold a log into trajectories, in open order.

        A closed run folds to its closing record. A run that never closed folds from its
        open event and the steps logged before the file ends, with no test result.
        """
        order: list[str] = []
        runs: dict[str, Trajectory] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                event = json.loads(line)
                kind, run_id = event.get("event"), event.get("trajectory_id")
                if kind == "open":
                    runs[run_id] = Trajectory(
                        task_id=event["task_id"],
                        task_type=event.get("task_type", "unknown"),
                        prompt=event["prompt"],
                        model=event.get("model", ""),
                        trajectory_id=run_id,
                        created_at=event.get("created_at", 0.0),
                    )
                    order.append(run_id)
                elif kind == "step" and run_id in runs:
                    runs[run_id].steps.append(ToolCall(**event["step"]))
                elif kind == "close":
                    runs[run_id] = Trajectory.from_dict(event["trajectory"])
                    if run_id not in order:
                        order.append(run_id)
        return [runs[run_id] for run_id in order]

    def _append(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
