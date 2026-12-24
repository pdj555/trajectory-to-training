"""The scrubbing gate: every known secret shape is redacted, ordinary text and code survive."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trajectory_to_training.scrub import REDACTED, find, is_secret_name, scrub_text, scrub_value

# Fake values, assembled at runtime so no secret-shaped literal sits in the repository.
F = "F4kE"
SECRETS = {
    "anthropic key": "sk-" + "ant-api03-" + F * 8,
    "openai key": "sk-" + "proj-" + F * 10,
    "stripe key": "sk_" + "live_" + F * 6,
    "aws access key": "AKIA" + "FAKEFAKEFAKEFAKE",
    "github token": "ghp_" + F * 9,
    "github fine-grained token": "github_pat_" + F * 8,
    "slack token": "xoxb-" + "1234-5678-" + F * 4,
    "google api key": "AIza" + "Sy" + F * 8 + "abc",
    "hugging face token": "hf_" + F * 9,
    "jwt": "eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJ" + "zdWIiOiIxMjM0NTY3ODkwIn0" + ".SflKxwRJSMeKKF2QT4fwpM",
}

# Text that carries a secret only by position, and the secret it carries.
PLACED = {
    "Authorization: Bearer " + F * 6: F * 6,
    "Authorization: Basic dXNlcjpodW50ZXIyaHVudGVyMg==": "dXNlcjpodW50ZXIyaHVudGVyMg==",
    "curl -H 'authorization: token " + F * 5 + "'": F * 5,
    "postgres://admin:hunter2hunter2@db.internal:5432/app": "hunter2hunter2",
    "OPENAI_API_KEY=" + F * 5: F * 5,
    "export AWS_SECRET_ACCESS_KEY=" + F * 10: F * 10,
    'DB_PASSWORD = "correct horse battery"': "correct horse battery",
    "GITHUB_TOKEN: " + F * 5: F * 5,
    '{"password": "hunter2", "user": "ada"}': "hunter2",
    "{'client_secret': '" + F * 4 + "'}": F * 4,
    '"api-key": "' + F * 4 + '"': F * 4,
}

# Must come through unchanged: names that only look like secret names, and ordinary code.
CLEAN = [
    '{"max_tokens": 1024, "token_count": 17}',
    "MAX_TOKENS=1024",
    "tokenizer = AutoTokenizer.from_pretrained(name)",
    "password = input('password: ')",
    'API_KEY = os.environ["API_KEY"]',
    "SECRET_KEY = os.environ.get('SECRET_KEY')",
    "https://example.com:8080/path?q=1",
    "git@github.com:pdj555/trajectory-to-training.git",
    "commit 1f3c9a7b2e4d5f60718293a4b5c6d7e8f9012345",
    "id 123e4567-e89b-12d3-a456-426614174000",
    "<li class='task-list-item'>the bearer of bad news</li>",
    "def split_cents(total, parts):\n    share, extra = divmod(total, parts)\n",
]


@pytest.mark.parametrize("kind", sorted(SECRETS))
def test_secret_shapes_are_redacted_anywhere_in_text(kind):
    secret = SECRETS[kind]
    text = f"step 3 output: key={secret}; retrying with {secret}\n"
    scrubbed = scrub_text(text)
    assert secret not in scrubbed
    assert REDACTED in scrubbed
    assert find(text)
    assert not find(scrubbed)


def test_private_key_blocks_are_redacted_whole():
    body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC" * 3
    pem = f"-----BEGIN PRIVATE KEY-----\n{body}\n-----END PRIVATE KEY-----"
    scrubbed = scrub_text(f"cat id_rsa\n{pem}\ndone")
    assert body not in scrubbed
    assert scrubbed == f"cat id_rsa\n{REDACTED}\ndone"
    # a key cut off mid-file is still redacted to the end
    assert body not in scrub_text(f"-----BEGIN RSA PRIVATE KEY-----\n{body}")


@pytest.mark.parametrize("text", sorted(PLACED))
def test_secrets_are_redacted_by_position(text):
    secret = PLACED[text]
    scrubbed = scrub_text(text)
    assert secret not in scrubbed
    assert REDACTED in scrubbed
    assert find(text)


def test_position_redaction_keeps_the_context():
    assert scrub_text("OPENAI_API_KEY=" + F * 5) == f"OPENAI_API_KEY={REDACTED}"
    assert scrub_text("postgres://admin:hunter2@db/app") == f"postgres://admin:{REDACTED}@db/app"


@pytest.mark.parametrize("text", CLEAN)
def test_ordinary_text_and_code_pass_unchanged(text):
    assert scrub_text(text) == text
    assert not find(text)


@pytest.mark.parametrize(
    ("key", "secret"),
    [
        ("password", True),
        ("github_token", True),
        ("X-Api-Key", True),
        ("aws_secret_access_key", True),
        ("Authorization", True),
        ("session_cookie", True),
        ("max_tokens", False),
        ("token_count", False),
        ("tokenizer", False),
        ("path", False),
        ("author", False),
    ],
)
def test_secret_names(key, secret):
    assert is_secret_name(key) is secret


def test_values_under_secret_names_are_replaced_at_any_depth():
    args = {
        "url": "https://api.example.com",
        "headers": {"Authorization": "Basic abc", "X-Api-Key": "plain-looking-value"},
        "body": [{"password": "hunter2"}, {"note": "uses " + SECRETS["github token"]}],
        "max_tokens": 512,
        "use_token": True,
        "token": None,
    }
    out = scrub_value(args)
    assert out["url"] == "https://api.example.com"
    assert out["headers"] == {"Authorization": REDACTED, "X-Api-Key": REDACTED}
    assert out["body"][0] == {"password": REDACTED}
    assert SECRETS["github token"] not in out["body"][1]["note"]
    assert out["max_tokens"] == 512
    assert out["use_token"] is True  # a flag says nothing secret
    assert out["token"] is None


SEPARATORS = st.sampled_from([" ", "\n", "\t", "=", ": ", ",", ";", "(", "'", '"', "<", "> "])
FILLER = st.text(st.characters(codec="ascii", exclude_categories=("Cc",)), max_size=40)


@settings(max_examples=300, deadline=None)
@given(
    kind=st.sampled_from(sorted(SECRETS)),
    before=FILLER,
    after=FILLER,
    left=SEPARATORS,
    right=SEPARATORS,
)
def test_a_planted_secret_never_survives_whatever_surrounds_it(kind, before, after, left, right):
    secret = SECRETS[kind]
    assert secret not in scrub_text(before + left + secret + right + after)


@settings(max_examples=500, deadline=None)
@given(st.text(max_size=200) | st.sampled_from(CLEAN + sorted(PLACED)))
def test_scrubbing_is_idempotent(text):
    once = scrub_text(text)
    assert scrub_text(once) == once


@pytest.mark.parametrize("name", ["API_KEY", "PASSWORD", "TOKEN", "SECRET"])
def test_unprefixed_environment_assignment(name):
    value = f"{name}={F * 5}"
    assert find(value)
    assert scrub_text(value) == f"{name}={REDACTED}"
