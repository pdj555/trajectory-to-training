"""Build receipts and all-or-nothing publication to a fresh directory."""

from __future__ import annotations

import json
import platform
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rows, scrub
from .check import Relabeled
from .families import families, validation_tasks
from .trajectory import Trajectory


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def prepare(runs: list[Trajectory]) -> None:
    """Validate recorded identities and labels before running any reviewer."""
    declared: dict[str, str] = {}
    seen: set[str] = set()
    for t in runs:
        for name in (t.trajectory_id, t.task_id, t.task_type, t.task_family or t.task_id):
            if not isinstance(name, str) or not name.strip() or scrub.find(name):
                raise ValueError("expected a nonempty identifier without secrets")
        if t.trajectory_id in seen:
            raise ValueError("build requires unique trajectory IDs")
        seen.add(t.trajectory_id)
        if t.task_family and declared.setdefault(t.task_id, t.task_family) != t.task_family:
            raise ValueError("conflicting families for one task")
        v = t.verification
        if v is not None and not (
            type(v.passed) is bool
            and type(v.tests_passed) is int
            and type(v.tests_total) is int
            and v.tests_total > 0
            and 0 <= v.tests_passed <= v.tests_total
            and (not v.passed or v.tests_passed == v.tests_total)
        ):
            raise ValueError("invalid recorded verification")
    for t in runs:
        t.task_family = declared.get(t.task_id, "")
        t.prompt = scrub.scrub_text(t.prompt)
        t.steps = [scrub.scrub_step(s) for s in t.steps]


def receipt(data: bytes, runs: list[Trajectory], reviewer: dict, report: Relabeled | None) -> dict:
    """Bind decisions to the original bytes. Reviewer diagnostics can contain secrets."""
    decisions = {}
    for t in runs:
        label = t.verification.passed if t.verification else None
        decision = "unlabeled" if label is None else "tests_pass" if label else "tests_fail"
        source = "none" if label is None else "tests"
        if report and t.trajectory_id in report.withheld:
            decision, source = "withheld", "none"
        elif report and t.passed:
            decision = "rejected" if t.trajectory_id in report.flipped else "accepted"
            source = report.sources[t.trajectory_id]
        decisions[t.trajectory_id] = {
            "task_id": t.task_id,
            "code_sha256": digest(t.final_code.encode()),
            "decision": decision,
            "source": source,
        }
    return {
        "version": 1,
        "python": platform.python_version(),
        "source_sha256": {p.name: digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")},
        "runs_sha256": digest(data),
        "reviewer": reviewer,
        "decisions": decisions,
        "decision_counts": Counter(d["decision"] for d in decisions.values()),
        "source_counts": Counter(d["source"] for d in decisions.values()),
    }


def publish(out: Path, sft: list[dict], pairs: list[dict], fraction: float, manifest: dict) -> None:
    if not sft and not pairs:
        raise SystemExit("no usable training examples, nothing written")
    combined = sft + pairs
    groups = families(combined)
    held = validation_tasks(combined, groups, fraction)
    manifest["tasks"] = {
        task: {"group": group, "split": "val" if task in held else "train"} for task, group in groups.items()
    }
    manifest["validation"] = "disabled" if not fraction else "held_out" if held else "unavailable"
    if fraction and not held:
        print("no independent validation family available, training only")
    train = [r for r in sft if r["task_id"] not in held]
    val = [r for r in sft if r["task_id"] in held]
    files = {
        "sft.jsonl": train,
        "sft_train.jsonl": train,
        "sft_val.jsonl": val,
        "preference.jsonl": [r for r in pairs if r["task_id"] not in held],
        "preference_val.jsonl": [r for r in pairs if r["task_id"] in held],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        manifest["files"] = {}
        for name, values in files.items():
            rows.write_jsonl(values, stage / name)
            manifest["files"][name] = {"rows": len(values), "sha256": digest((stage / name).read_bytes())}
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", "utf-8")
        stage.rename(out)
    print(
        f"{len(sft)} fine-tuning rows ({len(train)} train, {len(val)} val), "
        f"{len(pairs)} preference pairs ({len(files['preference_val.jsonl'])} val)"
    )
    print(f"wrote {out}/manifest.json and training and validation files")
