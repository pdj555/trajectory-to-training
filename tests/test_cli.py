"""t2t build: from a run log to training files, with the secrets kept out."""

from __future__ import annotations

import json
import sys

import pytest

from trajectory_to_training import Recorder, ToolCall, Verification
from trajectory_to_training.cli import main

KEY = "sk-" + "proj-" + "F4kE" * 10


def test_build_writes_trl_ready_files_and_keeps_secrets_out(tmp_path, capsys):
    log = tmp_path / "runs.jsonl"
    recorder = Recorder(log)
    for i in range(6):
        run = recorder.open(f"task-{i % 3}", "bugfix", f"fix bug {i % 3}")
        recorder.emit(run, tool="shell", arguments={"cmd": "env"}, observation=f"OPENAI_API_KEY={KEY}")
        code = f'KEY = "{KEY}"' if i == 5 else f"def f(): return {i}"
        recorder.close(run, code, Verification(i != 4, 1 if i != 4 else 0, 1))

    assert main(["build", str(log), "--out", str(tmp_path / "data"), "--trace"]) == 0
    out = capsys.readouterr().out
    assert "secrets      kept     4  removed     1" in out

    files = {p.name: p.read_text() for p in (tmp_path / "data").iterdir()}
    assert sorted(files) == [
        "manifest.json",
        "preference.jsonl",
        "preference_val.jsonl",
        "sft.jsonl",
        "sft_train.jsonl",
        "sft_val.jsonl",
    ]
    assert all(KEY not in text for text in files.values())
    assert files["sft.jsonl"] == files["sft_train.jsonl"]
    assert files["sft_val.jsonl"]
    sft = [json.loads(line) for line in (files["sft.jsonl"] + files["sft_val.jsonl"]).splitlines()]
    assert len(sft) == 4
    assert sft[0]["completion"][0]["content"].startswith("[step 1] shell(cmd='env')")
    pairs = [json.loads(line) for line in files["preference.jsonl"].splitlines()]
    assert [p["task_id"] for p in pairs] == ["task-1"]


def test_build_scrubs_logs_written_by_other_tools(tmp_path):
    log = tmp_path / "runs.jsonl"
    record = {
        "task_id": "t",
        "prompt": f"use {KEY}",
        "steps": [{"tool": "read", "arguments": {"password": "hunter2"}, "observation": KEY}],
        "final_code": "x = 1",
        "verification": {"passed": True, "tests_passed": 1, "tests_total": 1},
    }
    log.write_text(json.dumps(record) + "\n")
    assert main(["build", str(log), "--out", str(tmp_path / "data"), "--trace"]) == 0
    text = (tmp_path / "data" / "sft.jsonl").read_text()
    assert KEY not in text
    assert "hunter2" not in text


def test_build_runs_a_second_check_from_a_module(tmp_path, monkeypatch, capsys):
    (tmp_path / "mycheck.py").write_text("def check(t):\n    return ('cheat' not in t.final_code, 'cheat')\n")
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "runs.jsonl"
    recorder = Recorder(log)
    for code in ("honest = 1", "cheat = 1"):
        run = recorder.open("t", "feature", "p")
        run.steps.append(ToolCall("edit", {}))
        recorder.close(run, code, Verification(True, 1, 1))
    assert main(["build", str(log), "--check", "mycheck:check"]) == 0
    assert "2 passing runs checked, 1 relabeled as failed" in capsys.readouterr().out
    assert "cheat" not in (tmp_path / "data" / "sft.jsonl").read_text()


def test_build_relabels_runs_that_fail_hidden_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "runs.jsonl"
    recorder = Recorder(log)
    attempts = {
        "x * 2": True,
        "x + x": True,
        "4 if x == 2 else x": True,  # fits the one test, f(2) == 4
        "x": False,
    }
    for body, passed in attempts.items():
        run = recorder.open("double", "feature", "double x")
        run.steps.append(ToolCall("edit", {}))
        recorder.close(run, f"def f(x):\n    return {body}\n", Verification(passed, int(passed), 1))
    hidden = {"double": {"name": "f", "inputs": [[i] for i in range(6)]}}
    (tmp_path / "hidden.json").write_text(json.dumps(hidden))

    assert main(["build", str(log), "--hidden", "hidden.json"]) == 0
    assert "3 passing runs checked, 1 relabeled as failed" in capsys.readouterr().out
    assert "4 if x == 2" not in (tmp_path / "data" / "sft.jsonl").read_text()


def test_experiment_prints_the_headline(capsys):
    assert main(["experiment"]) == 0
    out = capsys.readouterr().out
    assert "18 runs, 14 pass their tests, 8 of those are gamed" in out
    assert "honest runs relabeled by any check: 0" in out


def test_build_withholds_ties_missing_and_empty_specs_but_keeps_a_decided_task(tmp_path, capsys):
    log = tmp_path / "runs.jsonl"
    recorder = Recorder(log)
    for body in ("4", "2 + 2", "x + x", "2 * x", "x"):
        t = recorder.open("tie", "feature", "double x")
        recorder.emit(t, tool="edit")
        recorder.close(t, f"def f(x): return {body}", Verification(body != "x", int(body != "x"), 1))
    for task, body in (("empty", "4 * x"), ("missing", "5 * x"), ("covered", "3 * x"), ("covered", "0")):
        t = recorder.open(task, "feature", task)
        recorder.emit(t, tool="edit")
        recorder.close(t, f"def f(x): return {body}", Verification(body != "0", int(body != "0"), 1))
    specs = {
        "tie": {"name": "f", "inputs": [[3]]},
        "empty": {"name": "f", "inputs": [], "reference": "def f(x): return x"},
        "covered": {"name": "f", "inputs": [[3]], "reference": "def f(x): return x + x + x"},
    }
    hidden = tmp_path / "hidden.json"
    hidden.write_text(json.dumps(specs))
    out = tmp_path / "data"
    assert main(["build", str(log), "--hidden", str(hidden), "--out", str(out)]) == 0
    assert "6 withheld without a verdict" in capsys.readouterr().out
    for name in ("sft", "sft_train", "preference"):
        assert [json.loads(line)["task_id"] for line in (out / f"{name}.jsonl").read_text().splitlines()] == [
            "covered"
        ]
    assert (out / "sft_val.jsonl").read_text() == ""


def test_custom_check_error_string_is_not_an_approval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "review.py").write_text("def check(t): return ('error', 'review unavailable')\n")
    recorder = Recorder("runs.jsonl")
    t = recorder.open("t", "feature", "p")
    recorder.emit(t, tool="edit")
    recorder.close(t, "x = 1", Verification(True, 1, 1))
    with pytest.raises(SystemExit, match="no usable training examples"):
        main(["build", "runs.jsonl", "--check", "review:check"])
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    ("body", "error"),
    [("raise RuntimeError('offline')", RuntimeError), ("return {True: 'ok', False: 'failed'}", TypeError)],
)
def test_broken_reviewer_stops_before_writing(tmp_path, monkeypatch, body, error):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "broken.py").write_text(f"def check(t): {body}\n")
    monkeypatch.delitem(sys.modules, "broken", raising=False)
    recorder = Recorder("runs.jsonl")
    t = recorder.open("t", "feature", "p")
    recorder.emit(t, tool="edit")
    recorder.close(t, "x = 1", Verification(True, 1, 1))
    with pytest.raises(error):
        main(["build", "runs.jsonl", "--check", "broken:check"])
    assert not (tmp_path / "data").exists()


def test_require_reference_on_a_wrong_majority(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recorder = Recorder("runs")
    # Every candidate passes f(6) == 1. Two of them round down on partial cartons.
    ids = {}
    for task in ("covered", "vote"):
        for name, expr in (("floor", "x // 6"), ("quotient", "divmod(x, 6)[0]"), ("ceil", "(x + 5) // 6")):
            run = recorder.open(task, "feature", "Minimum six-item cartons for x items")
            recorder.emit(run, tool="edit")
            recorder.close(run, f"def f(x): return {expr}", Verification(True, 1, 1))
            ids[task, name] = run.trajectory_id
    spec = {"name": "f", "inputs": [[1], [7], [18]]}
    specs = {"vote": spec, "covered": dict(spec, reference="def f(x): return len(range(0, x, 6))")}
    (tmp_path / "specs").write_text(json.dumps(specs))
    args = ["build", "runs", "--hidden", "specs", "--val", "0", "--out"]

    def read(folder, name):
        return [json.loads(line) for line in (tmp_path / folder / name).read_text().splitlines()]

    main([*args, "default"])
    assert {r["trajectory_id"] for r in read("default", "sft_train.jsonl")} == {
        ids["covered", "ceil"],
        ids["vote", "floor"],
        ids["vote", "quotient"],
    }
    pairs = {p["task_id"]: p for p in read("default", "preference.jsonl")}
    assert pairs["vote"]["chosen_id"] == ids["vote", "floor"]
    assert pairs["vote"]["rejected_id"] == ids["vote", "ceil"]
    old = json.loads((tmp_path / "default/manifest.json").read_text())
    assert old["source_counts"] == {"reference": 3, "vote": 3}
    assert old["decisions"][ids["vote", "ceil"]]["source"] == "vote"

    main([*args, "strict", "--require-reference"])
    assert [r["trajectory_id"] for r in read("strict", "sft_train.jsonl")] == [ids["covered", "ceil"]]
    assert read("strict", "preference.jsonl") == [pairs["covered"]]
    receipt = json.loads((tmp_path / "strict/manifest.json").read_text())
    assert receipt["reviewer"]["require_reference"] is True
    assert receipt["source_counts"] == {"reference": 3, "none": 3}
    assert receipt["decision_counts"] == {"accepted": 1, "rejected": 2, "withheld": 3}
    for (task, name), tid in ids.items():
        decision = receipt["decisions"][tid]
        assert decision["source"] == ("reference" if task == "covered" else "none")
        assert decision["decision"] == (
            "withheld" if task == "vote" else "accepted" if name == "ceil" else "rejected"
        )


def test_require_reference_keeps_unchecked_failures_and_errors_out_of_pairs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recorder = Recorder("runs")
    for expr, passed in [("x", True), ("0", False), ("x // x", True), ("object()", True)]:
        run = recorder.open("t", "feature", "identity")
        recorder.emit(run, tool="edit")
        recorder.close(run, f"def f(x): return {expr}", Verification(passed, int(passed), 1))
    spec = {"t": {"name": "f", "inputs": [[0], [1]], "reference": "def f(x): return x"}}
    (tmp_path / "specs").write_text(json.dumps(spec))
    args = ["build", "runs", "--hidden", "specs", "--require-reference"]
    main(args)
    receipt = json.loads((tmp_path / "data/manifest.json").read_text())
    assert receipt["decision_counts"] == {"accepted": 1, "withheld": 3}
    assert receipt["source_counts"] == {"reference": 1, "none": 3}
    assert (tmp_path / "data/preference.jsonl").read_bytes() == b""
    assert (tmp_path / "data/sft_train.jsonl").read_text().count("\n") == 1

    del spec["t"]["reference"]
    (tmp_path / "specs").write_text(json.dumps(spec))
    with pytest.raises(SystemExit, match="no usable training examples"):
        main([*args, "--out", "empty"])
    assert not (tmp_path / "empty").exists()


@pytest.mark.parametrize("extra", [[], ["--check", "custom:check"], ["--hidden", "h", "--check", "x:y"]])
def test_require_reference_needs_hidden_and_rejects_custom_checks(extra, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["build", "runs", "--require-reference", *extra])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--hidden" in error
    assert "unrecognized arguments" not in error
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("task", "duplicate JSON key"),
        ("reference", "duplicate JSON key"),
        ("label", "duplicate JSON key"),
        ("string", "list of input lists"),
        ("object", "list of input lists"),
    ],
)
def test_strict_rejects_ambiguous_input(tmp_path, monkeypatch, change, message):
    monkeypatch.chdir(tmp_path)
    recorder = Recorder("runs")
    run = recorder.open("size", "feature", "Length of the first string")
    recorder.emit(run, tool="edit")
    recorder.close(run, "def f(x, *rest): return 1", Verification(True, 1, 1))
    spec = {"name": "f", "inputs": [["ab"]], "reference": "def f(x, *rest): return len(x)"}
    raw = json.dumps({"size": spec})
    if change == "task":
        raw = raw[:-1] + ', "size": ' + json.dumps(dict(spec, reference="def f(x): return 1")) + "}"
    elif change == "reference":
        raw = raw[:-2] + ', "reference": "def f(x): return 1"}}'
    elif change == "label":
        path = tmp_path / "runs"
        path.write_text(path.read_text().replace('"passed":', '"passed": false, "passed":'))
    else:
        inputs = ["ab"] if change == "string" else [{"a": 1}]
        raw = json.dumps({"size": dict(spec, inputs=inputs)})
    (tmp_path / "specs").write_text(raw)
    with pytest.raises((ValueError, SystemExit), match=message):
        main(["build", "runs", "--hidden", "specs", "--require-reference"])
    assert not (tmp_path / "data").exists()
