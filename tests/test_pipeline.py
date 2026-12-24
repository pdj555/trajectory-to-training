"""Gates, dedup, and rows: what becomes training data, and in what shape."""

from __future__ import annotations

from trajectory_to_training import ToolCall, Trajectory, Verification, gates, rows
from trajectory_to_training.dedup import keep_first, structural_key

KEY = "ghp_" + "F4kE" * 9


def run(task="t", code="x = 1", passed=True, rate=(1, 1), steps=2, prompt="p"):
    return Trajectory(
        task_id=task,
        task_type="feature",
        prompt=prompt,
        steps=[ToolCall("edit", {}) for _ in range(steps)],
        final_code=code,
        verification=Verification(passed, *rate),
    )


def test_runs_with_a_secret_in_their_code_are_dropped_not_rewritten():
    clean, leaky = run(code="x = 1"), run(code=f"TOKEN = '{KEY}'")
    gate = gates.by_secrets([clean, leaky])
    assert gate.kept == [clean]
    assert gate.removed == 1
    assert leaky.final_code == f"TOKEN = '{KEY}'"


def test_run_all_reports_every_gate_in_order():
    batch = [
        run(code="a = 1"),
        run(code="a = 1"),  # exact duplicate
        run(code="b = 2", passed=False, rate=(0, 1)),
        run(code="c = 3", steps=0),
        run(code=f"k = '{KEY}'"),
    ]
    kept, report = gates.run_all(batch)
    assert [g.name for g in report] == ["verification", "length", "secrets", "dedup", "task cap"]
    assert [g.removed for g in report] == [1, 1, 1, 1, 0]
    assert [t.final_code for t in kept] == ["a = 1"]


def test_task_cap_keeps_the_best_runs_per_task():
    batch = [run(code=f"x = {i}", steps=10 - i) for i in range(5)]
    kept = gates.by_task_cap(batch, max_per_task=2).kept
    assert [len(t.steps) for t in kept] == [6, 7]


def test_structural_dedup_ignores_names_comments_and_docstrings():
    a = run(code="def f(xs):\n    return [x * 2 for x in xs]\n")
    b = run(code='def double(items):\n    """Double."""\n    # comment\n    return [i * 2 for i in items]\n')
    c = run(code="def f(xs):\n    return [x * 3 for x in xs]\n")
    assert structural_key(a) == structural_key(b) != structural_key(c)
    assert keep_first([a, b, c], key=structural_key) == [a, c]
    assert structural_key(run(code="def (")).startswith("exact:")


def test_rows_match_trls_conversational_formats():
    good = run(code="good", steps=3)
    worse = run(code="worse", passed=False, rate=(1, 4), steps=5)
    (sft,) = rows.sft_rows([good, worse])
    assert sft["prompt"] == [{"role": "user", "content": "p"}]
    assert sft["completion"] == [{"role": "assistant", "content": "good"}]
    (pair,) = rows.preference_rows([good, worse])
    assert pair["prompt"] == [{"role": "user", "content": "p"}]
    assert pair["chosen"] == [{"role": "assistant", "content": "good"}]
    assert pair["rejected"] == [{"role": "assistant", "content": "worse"}]


def test_trace_rows_put_the_steps_before_the_code():
    t = run(code="final")
    t.steps = [ToolCall("read", {"path": "a.py"}, "x" * 400)]
    content = rows.sft_row(t, include_trace=True)["completion"][0]["content"]
    assert content.startswith("[step 1] read(path='a.py')")
    assert content.endswith("Final code:\nfinal")
    assert "x" * 301 not in content


def test_preference_pairs_need_a_pass_and_a_failure_on_one_task():
    assert rows.preference_rows([run(task="a"), run(task="b", passed=False, rate=(0, 1))]) == []


def test_split_never_puts_one_task_on_both_sides():
    batch = [run(task=f"task-{i % 10}", prompt=f"return {i % 10}", code=f"x = {i}") for i in range(50)]
    train, val = rows.split(rows.sft_rows(batch), val_fraction=0.2)
    assert len(train) + len(val) == 50
    assert {r["task_id"] for r in train}.isdisjoint({r["task_id"] for r in val})
    assert len({r["task_id"] for r in val}) == 2
    assert rows.split(rows.sft_rows(batch)) == (train, val)  # seeded
