"""t2t: build training rows from recorded runs, or rerun the experiment.

t2t build runs.jsonl --out data/                      # gates, then sft, preference, train, val
t2t build runs.jsonl --hidden hidden.json --out data/  # relabel gamed runs first
t2t experiment                                        # the gamed-runs experiment, end to end

hidden.json maps each task id to the function its runs define, inputs the tests never use,
and a reference solution if there is one:
    {"split-cents": {"name": "split_cents", "inputs": [[7, 3], [0, 4]], "reference": "def ..."}}
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import marshal
import sys
from copy import deepcopy
from pathlib import Path

from . import experiment, export, gates, rows
from .check import Check, HiddenInputs, Spec, relabel
from .trajectory import from_jsonl, unique_object


def _load_check(spec: str) -> Check:
    """Import ``module:attribute`` from the current directory or the path."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise SystemExit(f"--check wants module:function, got {spec!r}")
    sys.path.insert(0, str(Path.cwd()))
    return getattr(importlib.import_module(module_name), attr)


def _load_specs(path: str, data: bytes, *, strict: bool = False) -> dict[str, Spec]:
    raw = json.loads(data, object_pairs_hook=unique_object if strict else None)
    try:
        specs = {}
        for task, s in raw.items():
            inputs = s["inputs"]
            if strict and (not isinstance(inputs, list) or not all(isinstance(a, list) for a in inputs)):
                raise TypeError("invalid argument lists")
            specs[task] = Spec(s["name"], [tuple(a) for a in inputs], s.get("reference"))
        return specs
    except (AttributeError, KeyError, TypeError) as e:
        raise SystemExit(f"{path}: each task wants a name and a list of input lists ({e!r})") from None


def build(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise SystemExit("choose a fresh --out directory, existing files are unchanged")
    if not 0 <= args.val < 1:
        raise SystemExit("--val must be in [0, 1)")
    data = Path(args.runs).read_bytes()
    original = runs = from_jsonl(data, unique_keys=args.require_reference)
    export.prepare(runs)
    report = None
    reviewer = {"mode": "tests"}
    check: Check | None = None
    if args.hidden is not None:
        hidden = Path(args.hidden).read_bytes()
        reviewer = {
            "mode": "hidden",
            "spec_sha256": export.digest(hidden),
            "require_reference": args.require_reference,
        }
        specs = _load_specs(args.hidden, hidden, strict=args.require_reference)
        check = HiddenInputs(runs, specs, require_reference=args.require_reference)
        for task, why in check.abstained.items():
            print(f"second check abstained on {task}: {why}")
    elif args.check is not None:
        check = _load_check(args.check)
        if not inspect.isfunction(check):
            raise SystemExit("--check requires a Python function")
        source = inspect.getsourcefile(check)
        if not source:
            raise SystemExit("--check requires a Python function with available source")
        reviewer = {
            "mode": "custom",
            "name": args.check,
            "source_sha256": export.digest(Path(source).read_bytes()),
            "code_sha256": export.digest(marshal.dumps(check.__code__.replace(co_filename=""))),
        }
        # A reviewer must not change the identity, label or program it is reviewing.
        original = deepcopy(runs)
    if check is not None:
        report = relabel(runs, check)
        if original != runs:
            raise ValueError("reviewer modified the input runs")
        runs = report.trajectories
        print(
            f"second check: {report.checked} passing runs checked, "
            f"{len(report.flipped)} relabeled as failed, "
            f"{len(report.withheld)} withheld without a verdict"
        )

    kept, report_gates = gates.run_all(runs, max_steps=args.max_steps, max_per_task=args.max_per_task)
    print(f"{len(runs)} runs")
    for g in report_gates:
        print(f"  {g.name:<12} kept {len(g.kept):>5}  removed {g.removed:>5}")

    sft = rows.sft_rows(kept, include_trace=args.trace)
    labeled = gates.by_secrets(gates.by_verification(runs, keep_failures=True).kept).kept
    pairs = rows.preference_rows(labeled)
    manifest = export.receipt(data, original, reviewer, report)
    manifest["options"] = {
        "trace": args.trace,
        "val": args.val,
        "max_steps": args.max_steps,
        "max_per_task": args.max_per_task,
    }
    export.publish(out, sft, pairs, args.val, manifest)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="t2t", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="training rows from a run log")
    b.add_argument("runs", help="a Recorder log or a file of trajectory lines")
    b.add_argument("--out", default="data", help="fresh output directory (default: data)")
    second = b.add_mutually_exclusive_group()
    second.add_argument(
        "--hidden", metavar="FILE", help="hidden inputs per task (withhold passes without a verdict)"
    )
    second.add_argument("--check", metavar="MODULE:FUNCTION", help="your own second check instead")
    b.add_argument(
        "--require-reference",
        action="store_true",
        help="with --hidden, use only reference comparisons for completions and both sides of pairs",
    )
    b.add_argument("--trace", action="store_true", help="put the tool calls before the code in completions")
    b.add_argument(
        "--val", type=float, default=0.2, help="target fraction of families held out (default: 0.2)"
    )
    b.add_argument("--max-steps", type=int, default=50)
    b.add_argument("--max-per-task", type=int, default=10)
    b.set_defaults(run=build)

    e = sub.add_parser("experiment", help="rerun the gamed-runs experiment")
    e.set_defaults(run=lambda _: experiment.main())

    args = parser.parse_args(argv)
    if args.command == "build" and args.require_reference and args.hidden is None:
        b.error("--require-reference requires --hidden")
    return args.run(args)
