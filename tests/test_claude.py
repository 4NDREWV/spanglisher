"""ClaudeProvider against tests/fake_claude.py. No real Claude Code is ever run."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from spanglisher.jobs import retry_after_seconds
from spanglisher.llm import (
    CLAUDE_LOGIN_COMMAND,
    ClaudeProvider,
    LLMBadOutput,
    LLMError,
    LLMNotLoggedIn,
    LLMRateLimited,
    LLMTimeout,
    LLMTransient,
    _claude_reset_hint,
)
from spanglisher.prompts import WINDOW_SCHEMA
from tests.test_llm import PROMPT, _running

FAKE = Path(__file__).with_name("fake_claude.py")


class Fake:
    def __init__(self, tmp_path: Path):
        self.config_dir = tmp_path / "claude"
        self.log = tmp_path / "claude-log.jsonl"
        self.slept: list[float] = []

    def provider(self, **options) -> ClaudeProvider:
        options.setdefault("sleep", self.slept.append)
        return ClaudeProvider(str(FAKE), config_dir=self.config_dir, **options)

    def runs(self, command: str = "ask") -> list[dict]:
        if not self.log.exists():
            return []
        records = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [record for record in records if record["command"] == command]


@pytest.fixture
def fake(tmp_path, monkeypatch) -> Fake:
    for name in ("FAKE_CLAUDE_MODE", "FAKE_CLAUDE_AUTH", "SPANGLISHER_CLAUDE_MODEL", "SPANGLISHER_CLAUDE_EFFORT",
                 "SPANGLISHER_CLAUDE_PARALLEL"):
        monkeypatch.delenv(name, raising=False)
    state = Fake(tmp_path)
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(state.log))
    return state


def test_runs_claude_without_tools_in_an_empty_directory(fake, monkeypatch):
    billed = ("JELLYFIN_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
              "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
    for name in billed:
        monkeypatch.setenv(name, "stray")

    result = fake.provider().complete(PROMPT, WINDOW_SCHEMA)

    assert result.data["cues"][0]["en"].startswith("EN: will ")
    assert (result.input_tokens, result.output_tokens) == (123, 7)  # all three kinds of input
    (run,) = fake.runs()
    argv = run["argv"]
    assert argv[:3] == ["-p", "--output-format", "json"]
    assert argv[argv.index("--tools") + 1] == ""
    assert {"--safe-mode", "--strict-mcp-config", "--no-session-persistence"} <= set(argv)
    assert "--bare" not in argv
    assert json.loads(argv[argv.index("--json-schema") + 1]) == WINDOW_SCHEMA
    assert (argv[argv.index("--model") + 1], argv[argv.index("--effort") + 1]) == ("sonnet", "low")
    assert run["prompt"] == PROMPT and PROMPT not in argv
    assert run["cwd_files"] == [] and run["billed_env"] == [] and fake.runs("status")[0]["billed_env"] == []
    assert run["config_dir"] == str(fake.config_dir.resolve())
    assert fake.config_dir.stat().st_mode & 0o777 == 0o700


def test_model_effort_and_parallel_come_from_the_environment(fake, monkeypatch):
    assert fake.provider().parallel == 2  # fewer than Codex: the processes are larger
    monkeypatch.setenv("SPANGLISHER_CLAUDE_MODEL", "opus")
    monkeypatch.setenv("SPANGLISHER_CLAUDE_EFFORT", "high")
    monkeypatch.setenv("SPANGLISHER_CLAUDE_PARALLEL", "8")
    provider = fake.provider()
    provider.complete(PROMPT, WINDOW_SCHEMA)
    argv = fake.runs()[0]["argv"]
    assert (argv[argv.index("--model") + 1], argv[argv.index("--effort") + 1]) == ("opus", "high")
    assert provider.parallel == 8
    monkeypatch.setenv("SPANGLISHER_CLAUDE_PARALLEL", "9")
    with pytest.raises(ValueError, match="SPANGLISHER_CLAUDE_PARALLEL"):
        fake.provider()


@pytest.mark.parametrize("method", ["claude.ai", "oauth_token"])
def test_a_subscription_login_is_used(fake, monkeypatch, method):
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", method)
    assert fake.provider().available() == (True, "")


def test_logged_out_names_the_command_to_run(fake, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "none")
    ok, reason = fake.provider().available()
    assert not ok and reason == (
        f"Claude is not logged in. Sign in as Settings in the web app shows: `{CLAUDE_LOGIN_COMMAND}`.")
    assert CLAUDE_LOGIN_COMMAND == "docker exec -it spanglisher claude auth login"


@pytest.mark.parametrize("method", ["api_key", "api_key_helper", "third_party", "something_new"])
def test_a_separately_billed_login_is_never_used(fake, monkeypatch, method):
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", method)
    provider = fake.provider()
    ok, reason = provider.available()
    assert not ok and "billed separately" in reason and CLAUDE_LOGIN_COMMAND in reason
    with pytest.raises(LLMNotLoggedIn):
        provider.complete(PROMPT, WINDOW_SCHEMA)
    assert fake.runs() == []


def test_a_login_rejected_during_a_call_shows_in_available(fake, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "logged_out")  # subtype "success", is_error true
    provider = fake.provider()
    with pytest.raises(LLMNotLoggedIn, match="Not logged in") as failure:
        provider.complete(PROMPT, WINDOW_SCHEMA)
    assert CLAUDE_LOGIN_COMMAND in str(failure.value) and len(fake.runs()) == 1
    ok, reason = provider.available()
    assert not ok and "rejected the login" in reason


def test_a_session_limit_keeps_its_reset_time(fake, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "session_limit")
    with pytest.raises(LLMRateLimited) as failure:
        fake.provider().complete(PROMPT, WINDOW_SCHEMA)
    assert failure.value.reset_hint == "at 3:45 PM"
    assert 0 < retry_after_seconds(failure.value.reset_hint) <= 86400
    assert fake.slept == [] and len(fake.runs()) == 1


@pytest.mark.parametrize("text, hint", [
    ("You've hit your session limit \u00b7 resets 3pm (Europe/Madrid)", "at 3:00 PM"),
    ("You've hit your weekly limit \u00b7 resets Dec 28, 3:45pm (Europe/Madrid)", "at Dec 28, 3:45 PM"),
    ("resets Dec 28, 2026 at 9am", "at Dec 28, 2026 9:00 AM"),
    ("You've hit your session limit", None),
])
def test_reset_times_are_read_as_the_job_queue_expects(text, hint):
    assert _claude_reset_hint(text) == hint


@pytest.mark.parametrize("mode", ["rate_limit", "credit"])
def test_other_limits_are_rate_limits(fake, monkeypatch, mode):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    with pytest.raises(LLMRateLimited) as failure:
        fake.provider().complete(PROMPT, WINDOW_SCHEMA)
    assert failure.value.reset_hint is None


def test_an_overloaded_server_is_retried_with_backoff(fake, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "transient")
    with pytest.raises(LLMTransient):
        fake.provider(backoff=(1.0, 2.0)).complete(PROMPT, WINDOW_SCHEMA)
    assert fake.slept == [1.0, 2.0] and len(fake.runs()) == 3


@pytest.mark.parametrize("mode, message", [("bad_output", "no JSON result"),
                                           ("no_structured", "no structured output")])
def test_unusable_answers_are_bad_output(fake, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    with pytest.raises(LLMBadOutput, match=message):
        fake.provider().complete(PROMPT, WINDOW_SCHEMA)


def test_timeout_kills_the_whole_process_group(fake, monkeypatch, tmp_path):
    pidfile = tmp_path / "grandchild"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    monkeypatch.setenv("FAKE_CLAUDE_PIDFILE", str(pidfile))
    with pytest.raises(LLMTimeout, match="Claude did not answer"):
        fake.provider(timeout=2).complete(PROMPT, WINDOW_SCHEMA)
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 5
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _running(pid)


def test_a_missing_claude_is_named(fake, tmp_path):
    provider = ClaudeProvider(str(tmp_path / "nope"), config_dir=fake.config_dir)
    assert not provider.installed()
    ok, reason = provider.available()
    assert not ok and "not installed" in reason and "WITH_CLAUDE=1" in reason
    with pytest.raises(LLMError, match="not installed"):
        provider.complete(PROMPT, WINDOW_SCHEMA)
