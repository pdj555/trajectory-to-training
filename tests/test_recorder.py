"""The recorder: steps land as they happen, appends never rewrite, secrets never reach the file."""

from __future__ import annotations

import json

from trajectory_to_training import Recorder, ToolCall, Trajectory, Verification, load, save

KEY = "sk-" + "ant-api03-" + "F4kE" * 8
AWS = "AKIA" + "FAKEFAKEFAKEFAKE"
BEARER = "F4kEtoken" * 3


def test_emit_appends_without_rewriting(tmp_path):
    path = tmp_path / "log.jsonl"
    recorder = Recorder(path)
    run = recorder.open("t1", "bugfix", "fix it")
    recorder.emit(run, tool="read", arguments={"path": "a.py"}, observation="ok")
    prefix = path.read_bytes()
    recorder.emit(run, tool="edit", arguments={"path": "a.py"}, observation="done")
    recorder.close(run, "code", Verification(True, 1, 1))
    full = path.read_bytes()
    assert full.startswith(prefix)
    assert len(full.decode().splitlines()) == 4  # open, two steps, close
    second = recorder.open("t2", "feature", "build it")
    recorder.close(second, "code2", Verification(False, 0, 1))
    assert path.read_bytes().startswith(full)


def test_a_recording_folds_back_into_the_same_record(tmp_path):
    path = tmp_path / "log.jsonl"
    recorder = Recorder(path)
    run = recorder.open("t1", "bugfix", "fix the parser", model="m")
    recorder.emit(run, ToolCall("read", {"path": "p.py"}, "saw it", 3.0))
    recorder.emit(run, tool="edit", arguments={"path": "p.py"}, observation="patched", latency_ms=5.0)
    recorder.close(run, "def f(): ...", Verification(True, 4, 5), 10, 20, 8.0)
    (loaded,) = Recorder.load(path)
    assert loaded == run
    assert load(path) == [run]


def test_planted_secrets_never_reach_the_file(tmp_path):
    path = tmp_path / "log.jsonl"
    recorder = Recorder(path)
    run = recorder.open("t1", "bugfix", f"debug with {KEY}")
    recorder.emit(
        run,
        tool="http",
        arguments={"aws_key": AWS, "password": "hunter2", "url": "https://example.com"},
        observation=f"auth failed for Bearer {BEARER}; key {KEY} rejected",
    )
    recorder.close(run, "code", Verification(True, 1, 1))
    raw = path.read_text()
    for secret in (KEY, AWS, "hunter2", BEARER):
        assert secret not in raw
    step = Recorder.load(path)[0].steps[0]
    assert step.arguments["password"] == "[REDACTED]"
    assert step.arguments["aws_key"] == "[REDACTED]"
    assert step.arguments["url"] == "https://example.com"


def test_steps_appended_around_emit_are_scrubbed_on_close(tmp_path):
    """A harness that appends to run.steps directly must not get a secret past the gate."""
    path = tmp_path / "log.jsonl"
    recorder = Recorder(path)
    run = recorder.open("t1", "bugfix", "fix it")
    run.steps.append(ToolCall("shell", {"cmd": "env"}, f"OPENAI_API_KEY={KEY}\nHOME=/root"))
    run.prompt += f" (token {KEY})"
    recorder.close(run, "code", Verification(True, 1, 1))
    assert KEY not in path.read_text()
    assert KEY not in json.dumps(run.to_dict())  # and the in-memory record matches the file
    assert "HOME=/root" in run.steps[0].observation


def test_the_final_code_is_never_rewritten(tmp_path):
    path = tmp_path / "log.jsonl"
    recorder = Recorder(path)
    run = recorder.open("t1", "bugfix", "fix it")
    code = f'API_KEY = "{KEY}"\n'
    recorder.close(run, code, Verification(True, 1, 1))
    assert Recorder.load(path)[0].final_code == code  # the gates drop this run instead


def test_an_unclosed_run_folds_from_its_events(tmp_path):
    path = tmp_path / "log.jsonl"
    recorder = Recorder(path)
    run = recorder.open("t1", "bugfix", "fix it")
    recorder.emit(run, tool="read", arguments={}, observation="halfway")
    (loaded,) = Recorder.load(path)
    assert loaded.verification is None
    assert [s.observation for s in loaded.steps] == ["halfway"]


def test_plain_trajectory_files_load_too(tmp_path):
    runs = [Trajectory("t1", "bugfix", "p", final_code="x", verification=Verification(True, 1, 1))]
    save(runs, tmp_path / "runs.jsonl")
    assert load(tmp_path / "runs.jsonl") == runs
