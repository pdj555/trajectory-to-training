"""The scrubbing gate: secrets in a run never reach a recording or a training row.

Agent runs read config files, print environments, and call authenticated APIs, so their
prompts and tool observations carry credentials. ``scrub_text`` redacts secret shaped
values in text; ``scrub_value`` also redacts anything stored under a secret named key.
Both are idempotent.

Final code is never rewritten, because it is the thing the label grades. A run whose final
code holds a secret is dropped instead (``gates.by_secrets``), using ``find``.

The gate is pattern based. It knows the common key formats and the places secrets sit
(headers, URLs, environment assignments, JSON keys). It does not catch a bare secret with no
recognizable shape, such as a password typed into an observation on its own.
"""

from __future__ import annotations

import re
from typing import Any

from .trajectory import ToolCall

REDACTED = "[REDACTED]"

# Values recognizable by shape alone, wherever they appear.
_TOKENS: dict[str, re.Pattern[str]] = {
    "private key": re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S
    ),
    "openai or anthropic key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "stripe key": re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}"),
    "aws access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
    "slack token": re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    "google api key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    "hugging face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
}

# Values recognizable by where they sit. Group 1 is kept, group 2 is the secret.
_ENV_NAME = (
    r"(?:[A-Z][A-Z0-9_]*)?(?:SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|API_?KEY|ACCESS_KEY|"
    r"PRIVATE_KEY|SECRET_KEY|CREDENTIALS?)\d*"
)
_PLACED: dict[str, re.Pattern[str]] = {
    "authorization header": re.compile(
        r"(?i)(\b(?:proxy-)?authorization:\s*(?:(?:bearer|basic|token|digest)\s+)?)([^\s\"',;]+)"
    ),
    "bearer token": re.compile(r"(?i)(\bbearer\s+)([A-Za-z0-9._~+/=-]{16,})"),
    "url credentials": re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(?=@)"),
    # SECRET_NAME=value, as in .env files, `export`, and `env` output. With spaces around
    # the "=", only a quoted value counts, so code such as `API_KEY = os.environ["API_KEY"]`
    # keeps its right side.
    "environment secret": re.compile(rf"\b({_ENV_NAME}=)([^\s\"'][^\s]*)"),
    "quoted environment secret": re.compile(rf"\b({_ENV_NAME}\s*[=:]\s*\")([^\"\n]+)"),
    "single quoted environment secret": re.compile(rf"\b({_ENV_NAME}\s*[=:]\s*')([^'\n]+)"),
    "yaml secret": re.compile(rf"(?m)^(\s*(?:-\s+)?{_ENV_NAME}:[ \t]+)(?![\"'$!{{<\[])(\S+)"),
    "quoted secret key": re.compile(
        r"(?i)([\"'](?:[\w-]*[_-])?(?:password|passwd|passphrase|secret|token|api[_-]?key|"
        r"access[_-]?key|private[_-]?key|authorization)[\"']\s*:\s*[\"'])([^\"']+)"
    ),
}

# Argument names whose values are secrets whatever they hold, compared without case,
# underscores, or dashes, and matched at the end of the name: "github_token" and
# "X-Api-Key" match, "max_tokens" and "token_count" do not.
_SECRET_NAMES = (
    "password",
    "passwd",
    "passphrase",
    "secret",
    "token",
    "apikey",
    "accesskey",
    "privatekey",
    "secretkey",
    "credential",
    "credentials",
    "authorization",
    "cookie",
)


def find(text: str) -> list[str]:
    """Kinds of secret found in ``text``, empty when it looks clean."""
    kinds = [kind for kind, pattern in _TOKENS.items() if pattern.search(text)]
    kinds += [kind for kind, pattern in _PLACED.items() if _placed_secret(pattern, text)]
    return kinds


def _placed_secret(pattern: re.Pattern[str], text: str) -> bool:
    return any(m.group(2) != REDACTED for m in pattern.finditer(text))


def scrub_text(text: str) -> str:
    """Redact secret shaped values in one string."""
    for pattern in _TOKENS.values():
        text = pattern.sub(REDACTED, text)
    for pattern in _PLACED.values():
        text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
    return text


def is_secret_name(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    return normalized.endswith(_SECRET_NAMES)


def scrub_value(value: Any, key: str = "") -> Any:
    """Scrub a JSON shaped value. Anything under a secret named key is replaced outright."""
    if key and is_secret_name(key) and not (value is None or value == "" or isinstance(value, bool)):
        return REDACTED
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, dict):
        # Drop the entire entry if the key itself contains a credential.
        # Renaming several keys to the same placeholder would lose their identity.
        return {k: scrub_value(v, str(k)) for k, v in value.items() if not find(str(k))}
    if isinstance(value, (list, tuple)):
        return [scrub_value(v) for v in value]
    return value


def scrub_step(step: ToolCall) -> ToolCall:
    """A copy of ``step`` with the tool name, arguments and observation scrubbed."""
    return ToolCall(
        tool=scrub_text(step.tool),
        arguments=scrub_value(step.arguments),
        observation=scrub_text(step.observation),
        latency_ms=step.latency_ms,
    )
