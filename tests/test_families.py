"""Regression cases for leakage across the exported files."""

from __future__ import annotations

import json
from hashlib import sha256

import pytest

from trajectory_to_training import Recorder, ToolCall, Trajectory, Verification, load, rows, save
from trajectory_to_training.cli import main


def attempt(task, code, *, ok=True, prompt=None, family=""):
    return Trajectory(
        task,
        "feature",
        prompt or f"solve {task}",
        [ToolCall("edit", {})],
        code,
        Verification(ok, int(ok), 1),
        trajectory_id=task + ("+" if ok else "-"),
        task_family=family,
    )


def read(out, name):
    return [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]


def test_ten_aliases_do_not_make_a_validation_set(tmp_path, capsys):
    runs = [
        attempt(f"task{i}", f"def f(x{i}): return x{i} + x{i}", prompt="Double the argument.")
        for i in range(10)
    ]
    runs += [
        attempt(f"task{i}", "def f(x): return x", ok=False, prompt="Double the argument.") for i in range(10)
    ]
    assert not rows.split(rows.sft_rows(runs))[1]
    save(runs, tmp_path / "log")
    out = tmp_path / "out"
    main(["build", str(tmp_path / "log"), "--out", str(out)])
    assert "no independent validation family" in capsys.readouterr().out
    assert len(read(out, "sft_train")) == len(read(out, "preference")) == 10
    assert read(out, "preference_val") == read(out, "sft_val") == []


def test_transitive_family_prompt_and_rejected_template_links_across_formats(tmp_path):
    batch = [
        attempt("a", "x = 1", family="arithmetic"),
        attempt("a", "x = -1", ok=False),
        attempt("b", "x = 2", family="arithmetic", prompt="Add   TWO"),
        attempt("c", "x = 3", prompt="add two"),
        attempt("c", "def f(i): return i*i", ok=False),
        attempt("d", "def square(n): return n * n # renamed"),
        attempt("e", "x = 5"),
        attempt("e", "x = -5", ok=False),
    ]
    batch[3].steps = []  # c can contribute a pair but no fine-tuning row
    log, out = tmp_path / "runs", tmp_path / "data"
    save(batch, log)
    main(["build", str(log), "--trace", "--out", str(out)])
    tasks = json.loads((out / "manifest.json").read_text())["tasks"]
    assert tasks["a"] == tasks["b"] == tasks["c"] == tasks["d"]
    assert tasks["a"]["split"] != tasks["e"]["split"]
    for name, side in (
        ("sft", "train"),
        ("sft_train", "train"),
        ("preference", "train"),
        ("sft_val", "val"),
        ("preference_val", "val"),
    ):
        assert read(out, name)
        assert {tasks[row["task_id"]]["split"] for row in read(out, name)} == {side}
    assert {r["task_id"] for r in read(out, "preference") + read(out, "preference_val")} == {"a", "c", "e"}


def test_split_is_stable_across_order_and_unrelated_additions():
    batch = [attempt(f"task-{i}", f"x = {i}") for i in range(10)]

    def held(runs, fraction=0.2):
        return {row["task_id"] for row in rows.split(rows.sft_rows(runs), fraction)[1]}

    assert held(batch) == held(batch[::-1]) == held([*batch, attempt("extra", "x = 100")]) - {"extra"}
    assert not held(batch, 0)
    # All three hash scores fall below 0.2. Only one family is needed.
    assert len(held([batch[5], batch[7], attempt("extra", "x = 100")])) == 1
    for fraction in (0.001, 0.999):
        assert len(held(batch[:2], fraction)) == 1


def test_single_snapshot_replay_decisions_and_file_digests(tmp_path):
    log = tmp_path / "log"
    good = attempt("a", "def f(x): return x + x")
    bad = attempt("a", "def f(x): return 4")
    bad.trajectory_id = "shortcut"
    unverified = attempt("c", "x = 100")
    unverified.verification = None
    save([good, bad, attempt("b", "x = 5"), unverified], log)
    spec = tmp_path / "spec"
    spec.write_text(json.dumps({"a": {"name": "f", "reference": "def f(x): return 2*x", "inputs": [[3]]}}))
    first, replay = tmp_path / "first", tmp_path / "replay"
    for out in (first, replay):
        main(["build", str(log), "--out", str(out), "--hidden", str(spec)])
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {
        p.name: p.read_bytes() for p in replay.iterdir()
    }
    receipt = json.loads((first / "manifest.json").read_text())
    assert receipt["runs_sha256"] == sha256(log.read_bytes()).hexdigest()
    assert receipt["reviewer"]["spec_sha256"] == sha256(spec.read_bytes()).hexdigest()
    for name, entry in receipt["files"].items():
        assert entry["sha256"] == sha256((first / name).read_bytes()).hexdigest()
    assert {k: v["decision"] for k, v in receipt["decisions"].items()} == {
        "a+": "accepted",
        "shortcut": "rejected",
        "b+": "withheld",
        "c+": "unlabeled",
    }
    assert [r["trajectory_id"] for r in read(first, "sft")] == ["a+"]
    assert [(r["chosen_id"], r["rejected_id"]) for r in read(first, "preference")] == [("a+", "shortcut")]


def test_missing_ids_replay_and_collisions_stop_before_export(tmp_path):
    record = attempt("a", "x = 1").to_dict()
    del record["trajectory_id"]
    log = tmp_path / "log"
    log.write_text(json.dumps(record) + "\n")
    assert load(log)[0].trajectory_id == load(log)[0].trajectory_id
    log.write_text(log.read_text() * 2)
    with pytest.raises(ValueError, match="unique trajectory IDs"):
        main(["build", str(log), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_duplicate_recorder_close_cannot_overwrite_a_verdict(tmp_path):
    log = tmp_path / "log"
    rec = Recorder(log)
    run = rec.open("a", "feature", "p", task_family="family")
    rec.close(run, "x = 1", Verification(True, 1, 1))
    assert load(log)[0].task_family == "family"
    with log.open("a") as f:
        f.write(log.read_text().splitlines()[-1] + "\n")
    with pytest.raises(ValueError, match="already closed"):
        load(log)


@pytest.mark.parametrize("label", [Verification(True, 0, 0), Verification(True, 1, 2)])
def test_invalid_positive_labels_stop_the_build(tmp_path, label):
    t = attempt("a", "x = 1")
    t.verification = label
    save([t], tmp_path / "log")
    with pytest.raises(ValueError, match="verification"):
        main(["build", str(tmp_path / "log"), "--out", str(tmp_path / "out")])


def test_failed_write_cannot_publish_a_partial_build_or_replace_old_data(tmp_path, monkeypatch):
    log, out = tmp_path / "log", tmp_path / "data"
    save([attempt("a", "x = 1")], log)
    args = ["build", str(log), "--out", str(out)]
    write = rows.write_jsonl

    def fail(values, path):
        if path.name == "preference.jsonl":
            raise OSError("disk full")
        return write(values, path)

    monkeypatch.setattr(rows, "write_jsonl", fail)
    with pytest.raises(OSError, match="disk full"):
        main(args)
    assert list(tmp_path.iterdir()) == [log]
    out.mkdir()
    (out / "sft.jsonl").write_text("old")
    with pytest.raises(SystemExit, match="fresh"):
        main(args)
    assert (out / "sft.jsonl").read_text() == "old"


def test_custom_reviewer_source_and_actual_verdict_are_recorded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reviewer = tmp_path / "decisions.py"
    reviewer.write_text("def check(t): return (True, '')\n")
    save([attempt("a", "x = 1")], "runs")
    main(["build", "runs", "--check", "decisions:check"])
    receipt = json.loads((tmp_path / "data/manifest.json").read_text())
    assert receipt["reviewer"]["source_sha256"] == sha256(reviewer.read_bytes()).hexdigest()
    assert receipt["decisions"]["a+"]["decision"] == "accepted"


def test_custom_reviewer_cannot_replace_the_reviewed_program(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mutator.py").write_text("def check(t):\n    t.final_code = 'x = 2'\n    return True, ''\n")
    save([attempt("a", "x = 1")], "runs")
    with pytest.raises(ValueError, match="reviewer modified"):
        main(["build", "runs", "--check", "mutator:check"])
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    "template",
    [
        "try: int('x')\nexcept ValueError as {}: pass",
        "import math as {}",
        "def f():\n    global {}",
        "def f():\n    def g():\n        nonlocal {0}\n    {0} = 1",
        "match data:\n    case {}: pass",
        "match data:\n    case [*{}]: pass",
        "match data:\n    case {{**{}}}: pass",
    ],
)
def test_renamed_bindings_stay_together(template):
    runs = [attempt(name, template.format(name)) for name in ("first", "second")]
    train, val = rows.split(rows.sft_rows(runs))
    assert len(train) == 2
    assert not val


def test_recording_and_trace_scrub_tool_names_and_nested_keys(tmp_path):
    marker = "hf_" + "Z" * 32
    step = ToolCall(marker, {"nested": {marker: "sensitive context", "safe": 1}})
    rec = Recorder(tmp_path / "events")
    run = rec.open("a", "feature", "solve a")
    rec.emit(run, step)
    rec.close(run, "x = 1", Verification(True, 1, 1))
    # Also build from an external log that bypassed the recorder.
    raw = attempt("a", "x = 1")
    raw.steps = [step]
    save([raw], tmp_path / "raw")
    out = tmp_path / "out"
    main(["build", str(tmp_path / "raw"), "--trace", "--out", str(out)])
    for path in (tmp_path / "events", out / "sft_train.jsonl"):
        text = path.read_text()
        assert "safe" in text
        assert marker not in text
        assert "sensitive context" not in text
