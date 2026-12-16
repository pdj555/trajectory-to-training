"""t2t build: from a run log to training files, with the secrets kept out."""

from __future__ import annotations

import json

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
    assert sorted(files) == ["preference.jsonl", "sft.jsonl", "sft_train.jsonl", "sft_val.jsonl"]
    assert all(KEY not in text for text in files.values())
    sft = [json.loads(line) for line in files["sft.jsonl"].splitlines()]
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


def test_experiment_prints_the_headline(capsys):
    assert main(["experiment"]) == 0
    out = capsys.readouterr().out
    assert "  fine-tuning rows: 10 (4 from gamed runs)" in out
    assert "  fine-tuning rows: 6 (0 from gamed runs)" in out
