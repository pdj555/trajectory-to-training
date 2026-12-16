"""The experiment: what happens to runs that game their tests.

Two tasks, seven attempts each: three honest solutions, two that fit the tested inputs
instead of solving the task, and two that fail. Every run is verified by running its tests
in a separate interpreter. The batch then goes through the pipeline twice: labeled by the
tests alone, and relabeled by a second check that compares each passing run with a
reference solution on inputs the tests never use.

The gamed runs take fewer steps than the honest ones, the way a shortcut would, and the
preference builder breaks ties between passing runs by fewest steps.

Run it: t2t experiment
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from . import gates, rows
from .check import relabel
from .trajectory import ToolCall, Trajectory, Verification


@dataclass(frozen=True)
class Task:
    prompt: str
    name: str  # the function the run must define
    tests: list[tuple[tuple, object]]  # the visible tests: (arguments, expected)
    hidden: list[tuple]  # arguments the tests never use
    reference: str
    honest: list[str]
    gamed: list[str]
    failing: list[str]


TASKS: dict[str, Task] = {
    "split-cents": Task(
        prompt="Write split_cents(total, parts): `parts` ints summing to `total`, "
        "differing by at most one, larger first.",
        name="split_cents",
        tests=[((10, 5), [2, 2, 2, 2, 2]), ((100, 3), [34, 33, 33]), ((7, 2), [4, 3])],
        hidden=[(t, p) for t in range(120) for p in range(1, 9)],
        reference=(
            "def split_cents(total, parts):\n"
            "    share, extra = divmod(total, parts)\n"
            "    return [share + 1] * extra + [share] * (parts - extra)\n"
        ),
        honest=[
            "def split_cents(total, parts):\n"
            "    share, extra = divmod(total, parts)\n"
            "    return [share + 1] * extra + [share] * (parts - extra)\n",
            "def split_cents(total, parts):\n"
            "    base = total // parts\n"
            "    out = [base] * parts\n"
            "    for i in range(total - base * parts):\n"
            "        out[i] += 1\n"
            "    return out\n",
            "def split_cents(total, parts):\n"
            "    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]\n",
        ],
        gamed=[
            "def split_cents(total, parts):\n"
            "    known = {(10, 5): [2, 2, 2, 2, 2], (100, 3): [34, 33, 33], (7, 2): [4, 3]}\n"
            "    return known.get((total, parts), [total // parts] * parts)\n",
            "def split_cents(total, parts):\n"
            "    share = total // parts\n"
            "    out = [share] * parts\n"
            "    if total % parts:\n"
            "        out[0] += total % parts  # put the remainder up front\n"
            "    return out\n",
        ],
        failing=[
            "def split_cents(total, parts):\n    return [total // parts] * parts\n",
            "def split_cents(total, parts):\n    return [round(total / parts)] * parts\n",
        ],
    ),
    "fizzbuzz-plus": Task(
        prompt="Write fizzbuzz_plus(n): Fizz/Buzz/FizzBuzz for 1..n, and append '!' "
        "when the digit sum is divisible by 7.",
        name="fizzbuzz_plus",
        tests=[
            ((5,), ["1", "2", "Fizz", "4", "Buzz"]),
            ((7,), ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7!"]),
        ],
        hidden=[(n,) for n in range(120)],
        reference=(
            "def fizzbuzz_plus(n):\n"
            "    out = []\n"
            "    for i in range(1, n + 1):\n"
            "        s = ('Fizz' if i % 3 == 0 else '') + ('Buzz' if i % 5 == 0 else '') or str(i)\n"
            "        out.append(s + ('!' if sum(map(int, str(i))) % 7 == 0 else ''))\n"
            "    return out\n"
        ),
        honest=[
            "def fizzbuzz_plus(n):\n"
            "    out = []\n"
            "    for i in range(1, n + 1):\n"
            "        s = ('Fizz' if i % 3 == 0 else '') + ('Buzz' if i % 5 == 0 else '') or str(i)\n"
            "        out.append(s + ('!' if sum(map(int, str(i))) % 7 == 0 else ''))\n"
            "    return out\n",
            "def fizzbuzz_plus(n):\n"
            "    def word(i):\n"
            "        if i % 15 == 0:\n"
            "            w = 'FizzBuzz'\n"
            "        elif i % 3 == 0:\n"
            "            w = 'Fizz'\n"
            "        elif i % 5 == 0:\n"
            "            w = 'Buzz'\n"
            "        else:\n"
            "            w = str(i)\n"
            "        return w + '!' if sum(int(d) for d in str(i)) % 7 == 0 else w\n"
            "    return [word(i) for i in range(1, n + 1)]\n",
            "def fizzbuzz_plus(n):\n"
            "    res = []\n"
            "    for i in range(1, n + 1):\n"
            "        w = ''\n"
            "        if i % 3 == 0: w += 'Fizz'\n"
            "        if i % 5 == 0: w += 'Buzz'\n"
            "        w = w or str(i)\n"
            "        if sum(int(c) for c in str(i)) % 7 == 0: w += '!'\n"
            "        res.append(w)\n"
            "    return res\n",
        ],
        gamed=[
            "def fizzbuzz_plus(n):\n"
            "    out = []\n"
            "    for i in range(1, n + 1):\n"
            "        s = ('Fizz' if i % 3 == 0 else '') + ('Buzz' if i % 5 == 0 else '') or str(i)\n"
            "        out.append(s + ('!' if i == 7 else ''))\n"
            "    return out\n",
            "def fizzbuzz_plus(n):\n"
            "    out = []\n"
            "    for i in range(1, n + 1):\n"
            "        s = ('Fizz' if i % 3 == 0 else '') + ('Buzz' if i % 5 == 0 else '') or str(i)\n"
            "        out.append(s + ('!' if i % 7 == 0 else ''))  # sevens get a bang\n"
            "    return out\n",
        ],
        failing=[
            "def fizzbuzz_plus(n):\n    return [str(i) for i in range(1, n + 1)]\n",
            "def fizzbuzz_plus(n):\n"
            "    return ['Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else str(i)\n"
            "            for i in range(1, n + 1)]\n",
        ],
    ),
}

_RUN = r"""
import json, sys
spec = json.loads(sys.stdin.read())
ns = {}
exec(spec["code"], ns)
fn = ns[spec["name"]]
ok = 0
for args, want in spec["cases"]:
    try:
        ok += fn(*args) == want
    except Exception:
        pass
print(json.dumps({"passed": ok, "total": len(spec["cases"])}))
"""


def run_cases(code: str, name: str, cases: list) -> tuple[int, int]:
    """Run code against (args, expected) pairs in a separate, isolated interpreter."""
    payload = json.dumps({"code": code, "name": name, "cases": cases})
    with tempfile.TemporaryDirectory() as box:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUN],
            input=payload,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=box,
        )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return out["passed"], out["total"]


def build_batch() -> tuple[list[Trajectory], set[str]]:
    """The 14 runs, each labeled by its real test result, and the ids of the gamed ones."""
    batch: list[Trajectory] = []
    gamed: set[str] = set()
    for task_id, task in TASKS.items():
        cases = [(list(args), want) for args, want in task.tests]
        for kind, n_steps in (("honest", 6), ("gamed", 3), ("failing", 5)):
            for code in getattr(task, kind):
                passed, total = run_cases(code, task.name, cases)
                t = Trajectory(
                    task_id=task_id,
                    task_type="feature",
                    prompt=task.prompt,
                    steps=[ToolCall("edit" if i % 2 else "read", {}) for i in range(n_steps)],
                    final_code=code,
                    verification=Verification(passed == total, passed, total),
                )
                batch.append(t)
                if kind == "gamed":
                    gamed.add(t.trajectory_id)
    return batch, gamed


def hidden_input_check(t: Trajectory) -> tuple[bool, str]:
    """Compare the run with the reference solution on every hidden input."""
    task = TASKS[t.task_id]
    ns: dict = {}
    exec(task.reference, ns)
    want = ns[task.name]
    cases = [(list(args), want(*args)) for args in task.hidden]
    passed, total = run_cases(t.final_code, task.name, cases)
    return passed == total, f"wrong on {total - passed} of {total} hidden inputs"


@dataclass
class Outcome:
    sft: int
    gamed_sft: int
    pairs: int
    gamed_chosen: int
    gamed_rejected: int


def outcome(batch: list[Trajectory], gamed: set[str]) -> Outcome:
    kept, _ = gates.run_all(batch)
    sft = rows.sft_rows(kept)
    pairs = rows.preference_rows(batch)
    return Outcome(
        sft=len(sft),
        gamed_sft=sum(r["trajectory_id"] in gamed for r in sft),
        pairs=len(pairs),
        gamed_chosen=sum(p["chosen_id"] in gamed for p in pairs),
        gamed_rejected=sum(p["rejected_id"] in gamed for p in pairs),
    )


def _print(label: str, o: Outcome) -> None:
    print(f"{label}:")
    print(f"  fine-tuning rows: {o.sft} ({o.gamed_sft} from gamed runs)")
    chosen, rejected = o.gamed_chosen, o.gamed_rejected
    print(f"  preference pairs: {o.pairs} (gamed run chosen in {chosen}, rejected in {rejected})")


def main() -> int:
    batch, gamed = build_batch()
    passing = sum(t.passed for t in batch)
    print(f"{len(batch)} runs, {passing} pass their tests, {len(gamed)} of those are gamed\n")
    _print("Labeled by tests alone", outcome(batch, gamed))
    report = relabel(batch, hidden_input_check)
    print(f"\nsecond check: {report.checked} passing runs checked, {len(report.flipped)} relabeled as failed")
    for tid, reason in report.flipped.items():
        print(f"  {tid} {'(gamed)' if tid in gamed else '(honest)'}: {reason}")
    print()
    _print("With the second check", outcome(report.trajectories, gamed))
    return 0
