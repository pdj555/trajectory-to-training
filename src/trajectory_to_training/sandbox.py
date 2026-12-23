"""Run a candidate function on inputs, in a separate interpreter that never sees the answers.

A check that sends the expected answers into the process running the candidate can be
beaten without solving anything: the candidate can return an object whose ``==`` is always
true, or read the expected value out of the checker's stack frame. Frontier models have
done both to real graders (METR, "Recent Frontier Models Are Reward Hacking", 2025).

So the answers stay out. ``call`` sends only the inputs. The child encodes each return
value as plain JSON, using exact types, so no object of the candidate's survives the trip,
and the parent compares the encodings in its own process. A child that lies about its
outputs gains nothing unless it can compute the right ones.

The child also runs with no site-packages and an audit hook that refuses file writes,
reads outside the standard library, network calls, subprocesses, and ctypes. Those block
the cheap ways to find a reference solution or tamper with the host; this is not a
security boundary against native code. Candidates must be pure functions over the
standard library.
"""

from __future__ import annotations

import json
import secrets
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

_CHILD = r"""
import json, math, os, sys, sysconfig

def main():
    spec = json.loads(sys.stdin.read())
    report, write = spec.pop("nonce"), sys.stdout.write
    sys.stdout = sys.stderr  # the candidate's prints never reach the result channel

    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    except (ImportError, ValueError, OSError):
        pass

    stdlib = tuple({os.path.realpath(sysconfig.get_paths()[k]) + os.sep for k in ("stdlib", "platstdlib")})
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    refused = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
               "os.fork", "os.kill", "ctypes.", "shutil.", "os.remove", "os.rename", "os.mkdir",
               "os.rmdir", "os.symlink", "os.link", "os.truncate", "os.chmod", "os.chown")

    def hook(event, args):
        if event.startswith(refused):
            raise PermissionError(f"sandbox: {event} refused")
        if event == "open":
            path, mode, flags = args
            if (flags or 0) & writes or (mode and any(c in mode for c in "wax+")):
                raise PermissionError("sandbox: file writes refused")
            if type(path) is int:
                return
            if type(path) not in (str, bytes) or not os.path.realpath(os.fsdecode(path)).startswith(stdlib):
                raise PermissionError(f"sandbox: reading {path!r} refused")

    sys.addaudithook(hook)

    # Keep diagnostics separate from return values. A normal dict can look like an error.
    error = ""
    def encode(v):
        nonlocal error
        t = type(v)
        if v is None or t is bool or t is int or t is str:
            return v
        if t is float:
            return v if math.isfinite(v) else {"__float__": repr(v)}
        if t is list or t is tuple:
            return [encode(x) for x in v]
        if t is dict and all(type(k) is str for k in v):
            obj = {k: encode(x) for k, x in v.items()}
            # Escape both the nonfinite number tag and the escape tag itself.
            if len(obj) == 1 and ("__float__" in obj or "__dict__" in obj):
                return {"__dict__": obj}
            return obj
        error = "unsupported return type"
        return {"__unencodable__": t.__name__}

    ns = {"__name__": "candidate"}
    exec(compile(spec["code"], "<candidate>", "exec"), ns)
    fn = ns[spec["name"]]
    out = []
    for args in spec["inputs"]:
        try:
            out.append(encode(fn(*args)))
        except Exception as e:
            error = "exception on hidden input"
            out.append({"__raised__": type(e).__name__})
    write(report + json.dumps([out, error]) + "\n")
    sys.__stdout__.flush()

main()
"""


@dataclass(frozen=True)
class Outputs:
    """Encoded values for diagnostics. Only complete, error-free results can supply answers."""

    values: list | None
    error: str = ""


def call(code: str, name: str, inputs: Sequence[Sequence], timeout: float = 30.0) -> Outputs:
    """Define ``name`` from ``code`` in a fresh interpreter and call it on each input."""
    nonce = secrets.token_hex(16)
    payload = json.dumps({"code": code, "name": name, "inputs": [list(a) for a in inputs], "nonce": nonce})
    with tempfile.TemporaryDirectory() as box:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _CHILD],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=box,
            )
        except subprocess.TimeoutExpired:
            return Outputs(None, f"timed out after {timeout:g}s")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(nonce)]
    if proc.returncode or not lines:
        last = proc.stderr.strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
        return Outputs(None, last[0][:200])
    try:
        result = json.loads(lines[-1][len(nonce) :])
    except json.JSONDecodeError:
        return Outputs(None, "unreadable output")
    if not isinstance(result, list) or len(result) != 2 or not isinstance(result[1], str):
        return Outputs(None, "invalid result")
    values, error = result
    if not isinstance(values, list) or len(values) != len(inputs):
        return Outputs(None, "wrong number of outputs")
    return Outputs(values, error)


def same(a: object, b: object) -> bool:
    """Equal as encoded values: lists and tuples match, 1 and True do not."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
