"""No test may run a real Claude Code or Codex, or touch the logins of whoever runs the tests."""

import pytest


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch, tmp_path):
    """A test that wants one points these at the fake in tests/ and a folder of its own."""
    monkeypatch.setenv("SPANGLISHER_CODEX_BIN", "/nonexistent/codex")
    monkeypatch.setenv("SPANGLISHER_CLAUDE_BIN", "/nonexistent/claude")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
