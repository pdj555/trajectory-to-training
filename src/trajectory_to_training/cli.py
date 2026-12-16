"""t2t: build training rows from recorded runs, or rerun the experiment.

t2t build runs.jsonl --out data/     # gates, then sft, preference, train and val files
t2t experiment                       # the gamed-runs experiment, end to end
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from . import experiment, gates, rows
from .check import Check, relabel
from .scrub import scrub_step, scrub_text
from .trajectory import load


def _load_check(spec: str) -> Check:
    """Import ``module:attribute`` from the current directory or the path."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise SystemExit(f"--check wants module:function, got {spec!r}")
    sys.path.insert(0, str(Path.cwd()))
    return getattr(importlib.import_module(module_name), attr)


def build(args: argparse.Namespace) -> int:
    runs = load(args.runs)
    for t in runs:  # logs from other tools never passed the gate; scrubbing is idempotent
        t.prompt = scrub_text(t.prompt)
        t.steps = [scrub_step(s) for s in t.steps]
    if args.check:
        report = relabel(runs, _load_check(args.check))
        runs = report.trajectories
        print(
            f"second check: {report.checked} passing runs checked, {len(report.flipped)} relabeled as failed"
        )

    kept, report_gates = gates.run_all(runs, max_steps=args.max_steps, max_per_task=args.max_per_task)
    print(f"{len(runs)} runs")
    for g in report_gates:
        print(f"  {g.name:<12} kept {len(g.kept):>5}  removed {g.removed:>5}")

    sft = rows.sft_rows(kept, include_trace=args.trace)
    labeled = gates.by_secrets(gates.by_verification(runs, keep_failures=True).kept).kept
    pairs = rows.preference_rows(labeled)
    train, val = rows.split(sft, val_fraction=args.val)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows.write_jsonl(sft, out / "sft.jsonl")
    rows.write_jsonl(train, out / "sft_train.jsonl")
    rows.write_jsonl(val, out / "sft_val.jsonl")
    rows.write_jsonl(pairs, out / "preference.jsonl")
    print(f"{len(sft)} fine-tuning rows ({len(train)} train, {len(val)} val), {len(pairs)} preference pairs")
    print(f"wrote {out}/sft.jsonl, sft_train.jsonl, sft_val.jsonl, preference.jsonl")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="t2t", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="training rows from a run log")
    b.add_argument("runs", help="a Recorder log or a file of trajectory lines")
    b.add_argument("--out", default="data", help="output directory (default: data)")
    b.add_argument("--check", metavar="MODULE:FUNCTION", help="second check to run on passing runs")
    b.add_argument("--trace", action="store_true", help="put the tool calls before the code in completions")
    b.add_argument("--val", type=float, default=0.2, help="fraction of tasks held out (default: 0.2)")
    b.add_argument("--max-steps", type=int, default=50)
    b.add_argument("--max-per-task", type=int, default=10)
    b.set_defaults(run=build)

    e = sub.add_parser("experiment", help="rerun the gamed-runs experiment")
    e.set_defaults(run=lambda _: experiment.main())

    args = parser.parse_args(argv)
    return args.run(args)
