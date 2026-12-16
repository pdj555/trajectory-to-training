"""Turn coding-agent runs into training data, with a second check that drops runs that gamed their tests."""

from .check import Check, HiddenInputs, Relabeled, Spec, relabel
from .gates import Gate, run_all
from .recorder import Recorder
from .rows import preference_rows, sft_rows, split, write_jsonl
from .scrub import scrub_text, scrub_value
from .trajectory import ToolCall, Trajectory, Verification, load, save

__all__ = [
    "Check",
    "Gate",
    "HiddenInputs",
    "Recorder",
    "Relabeled",
    "Spec",
    "ToolCall",
    "Trajectory",
    "Verification",
    "load",
    "preference_rows",
    "relabel",
    "run_all",
    "save",
    "scrub_text",
    "scrub_value",
    "sft_rows",
    "split",
    "write_jsonl",
]
