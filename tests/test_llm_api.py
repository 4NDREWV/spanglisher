"""The /api/llm endpoints against tests/fake_codex.py and tests/fake_claude.py. No real CLI is ever run."""

from __future__ import annotations

import json
import logging
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spanglisher import llm
from spanglisher.config import Config
from spanglisher.llm import CLAUDE_LOGIN_COMMAND, ClaudeProvider, CodexProvider
from tests.test_llm import _running
from tests.test_service import FakeRunner, listing, make_app, touch, wait_for

TESTS = Path(__file__).parent


class Fakes:
    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.codex_home = tmp_path / "codex-home"
        self.claude_home = tmp_path / "claude-home"
        self.runner = FakeRunner()

    def app(self, config: Config | None = None, **overrides):
        overrides.setdefault("codex", CodexProvider(str(TESTS / "fake_codex.py"), codex_home=self.codex_home))
        overrides.setdefault("claude", ClaudeProvider(str(TESTS / "fake_claude.py"),
                                                      config_dir=self.claude_home))
        return make_app(self.tmp_path, self.runner, config, **overrides)

    def sign_in(self) -> None:
        self.codex_home.mkdir(exist_ok=True)
        (self.codex_home / "auth.json").write_text("chatgpt")

    def approve(self) -> None:
        (self.codex_home / "approve").touch()

    def runs(self, cli: str, command: str | None = None) -> list[dict]:
        log = self.tmp_path / f"{cli}.jsonl"
        records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return [record for record in records if command in (None, record["command"])]

    def grandchild(self) -> int:
        return int(wait_for(lambda: (self.tmp_path / "pid").exists() and (self.tmp_path / "pid").read_text()))


@pytest.fixture
def fakes(tmp_path, monkeypatch) -> Fakes:
    for name in ("FAKE_CODEX_MODE", "FAKE_CODEX_LOGIN", "FAKE_CODEX_PIDFILE", "FAKE_CLAUDE_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FAKE_CODEX_AUTH", "file")
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "none")
    monkeypatch.setenv("FAKE_CODEX_LOG", str(tmp_path / "codex.jsonl"))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "claude.jsonl"))
    touch(tmp_path / "media" / "Show" / "Show.S01E01.mkv")
    return Fakes(tmp_path)


@pytest.fixture
def client(fakes):
    with TestClient(fakes.app()) as client:
        yield client


def status(client) -> dict:
    response = client.get("/api/llm")
    assert response.status_code == 200, response.text
    return response.json()


def login_in_state(client, state: str) -> dict:
    return wait_for(lambda: (found := status(client)["codex"]["login"]) and found["state"] == state and found,
                    timeout=15)


def gone(pid: int) -> None:
    wait_for(lambda: not _running(pid))


def test_nobody_is_signed_in_at_first(client):
    assert status(client) == {
        "choice": "auto",
        "active": None,
        "codex": {"installed": True, "logged_in": False, "checking": False,
                  "reason": f"Codex is not logged in. {llm.LOGIN_HINT}", "login": None},
        "claude": {"installed": True, "logged_in": False, "checking": False,
                   "reason": f"Claude is not logged in. {llm.CLAUDE_LOGIN_HINT}",
                   "command": CLAUDE_LOGIN_COMMAND},
    }


def test_codex_signs_in_from_the_web_app(client, fakes, monkeypatch, caplog):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-stray")
    caplog.set_level(logging.DEBUG)
    assert status(client)["codex"]["logged_in"] is False  # cached for a minute

    response = client.post("/api/llm/codex/login")
    assert response.status_code == 202
    assert response.json()["codex"]["login"]["state"] in ("starting", "waiting")
    login = login_in_state(client, "waiting")
    assert (login["url"], login["code"]) == ("https://auth.openai.com/codex/device", "GH71-TWJVP")
    assert 890 <= login["expires_in_s"] <= 900 and login["error"] is None
    assert client.post("/api/llm/codex/login").json()["codex"]["login"]["code"] == "GH71-TWJVP"
    (run,) = fakes.runs("codex", "login")  # two starts, one process
    assert run["stdin"] == "/dev/null" and run["billed_env"] == [] and run["cwd_files"] == []
    assert run["codex_home"] == str(fakes.codex_home.resolve())
    assert fakes.codex_home.stat().st_mode & 0o777 == 0o700

    fakes.approve()
    login = login_in_state(client, "done")
    assert login == {"state": "done", "url": None, "code": None, "expires_in_s": None, "error": None}
    found = status(client)
    assert found["codex"]["logged_in"] is True and found["active"] == "codex"
    assert client.get("/api/health").json()["codex"] == {"available": True, "reason": None}
    gone(run["pid"])
    assert "GH71-TWJVP" not in caplog.text


@pytest.mark.parametrize("what, error", [
    ("fail", "exit status 1"),
    ("garbage", "no sign-in link"),
    ("wrong_host", "no sign-in link"),
    ("api_key", "billed separately"),
])
def test_a_sign_in_that_goes_wrong_says_why(client, fakes, monkeypatch, caplog, what, error):
    monkeypatch.setenv("FAKE_CODEX_LOGIN", what)
    monkeypatch.setattr(llm, "LOGIN_CODE_WAIT_S", 3.0)
    client.post("/api/llm/codex/login")
    if what == "api_key":
        login_in_state(client, "waiting")
        fakes.approve()
    login = login_in_state(client, "failed")
    assert error in login["error"] and (login["url"], login["code"]) == (None, None)
    if what != "api_key":
        assert llm.DEVICE_CODE_HINT in login["error"]
    body = client.get("/api/llm").text
    assert "sk-" not in body and "evil.example" not in body and "something else" not in body
    assert status(client)["codex"]["logged_in"] is False
    gone(fakes.runs("codex", "login")[0]["pid"])
    assert "GH71-TWJVP" not in caplog.text


def test_a_sign_in_nobody_approves_ends(client, fakes, monkeypatch):
    monkeypatch.setattr(llm, "LOGIN_TIMEOUT_S", 2.0)
    client.post("/api/llm/codex/login")
    assert "not approved in time" in login_in_state(client, "failed")["error"]
    gone(fakes.runs("codex", "login")[0]["pid"])


@pytest.mark.parametrize("how", ["cancel", "shutdown"])
def test_cancelling_and_shutting_down_leave_no_process(fakes, monkeypatch, how):
    monkeypatch.setenv("FAKE_CODEX_PIDFILE", str(fakes.tmp_path / "pid"))
    with TestClient(fakes.app()) as client:
        client.post("/api/llm/codex/login")
        login_in_state(client, "waiting")
        pids = [fakes.runs("codex", "login")[0]["pid"], fakes.grandchild()]
        assert all(map(_running, pids))
        if how == "cancel":
            response = client.delete("/api/llm/codex/login")
            assert response.status_code == 200 and response.json()["codex"]["login"] is None
            for pid in pids:
                gone(pid)
    for pid in pids:
        gone(pid)


def test_signing_out(client, fakes):
    fakes.sign_in()
    assert status(client)["active"] == "codex"
    response = client.post("/api/llm/codex/logout")
    assert response.status_code == 200
    assert response.json()["codex"]["logged_in"] is False and response.json()["active"] is None
    assert not (fakes.codex_home / "auth.json").exists()


def test_no_sign_out_during_an_analysis(client, fakes):
    fakes.sign_in()
    release = threading.Event()
    real = fakes.runner

    def slow(request, progress):
        assert release.wait(10)
        return real(request, progress)

    client.app.state.services.jobs.runner = slow
    episode = listing(client)[1]
    assert client.post(f"/api/episodes/{episode['id']}/ingest").status_code == 202
    response = client.post("/api/llm/codex/logout")
    assert response.status_code == 409 and "analysis is running" in response.json()["detail"]
    assert (fakes.codex_home / "auth.json").exists() and fakes.runs("codex", "logout") == []
    release.set()
    assert client.app.state.services.jobs.wait_idle()
    assert client.post("/api/llm/codex/logout").status_code == 200


def test_a_failed_sign_out_is_reported(client, fakes, monkeypatch):
    fakes.sign_in()
    monkeypatch.setenv("FAKE_CODEX_MODE", "logout_fails")
    response = client.post("/api/llm/codex/logout")
    assert response.status_code == 502 and "could not sign out" in response.json()["detail"]
    assert status(client)["codex"]["logged_in"] is True


def test_the_choice_is_kept_and_wins_over_the_environment(fakes):
    config = Config(data_dir=fakes.tmp_path / "data", media_dir=fakes.tmp_path / "media", provider="codex")
    with TestClient(fakes.app(config)) as client:
        assert status(client)["choice"] == "codex"
        for bad in ({"choice": "gpt"}, {}, {"choice": "codex", "more": 1}, {"choice": None}):
            assert client.put("/api/llm", json=bad).status_code == 422, bad
        response = client.put("/api/llm", json={"choice": "dictionary"})
        assert response.status_code == 200 and response.json()["choice"] == "dictionary"
        assert client.get("/api/health").json()["codex"] == {
            "available": False, "reason": "Dictionary mode is chosen in Settings"}
        episode = listing(client)[1]
        client.post(f"/api/episodes/{episode['id']}/ingest")  # no restart needed
        assert client.app.state.services.jobs.wait_idle()
        assert fakes.runner.requests[-1].provider == "dictionary"
    with TestClient(fakes.app(config)) as client:
        assert status(client)["choice"] == "dictionary"
    (fakes.tmp_path / "data" / "llm.json").write_text("{half")
    with TestClient(fakes.app(config)) as client:
        assert status(client)["choice"] == "codex"


@pytest.mark.parametrize("codex, claude, choice, active", [
    (True, True, "auto", "codex"),
    (False, True, "auto", "claude"),
    (False, False, "auto", None),
    (True, True, "claude", "claude"),
    (False, True, "codex", None),
    (True, True, "dictionary", None),
])
def test_which_engine_the_next_analysis_uses(fakes, monkeypatch, codex, claude, choice, active):
    if codex:
        fakes.sign_in()
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "claude.ai" if claude else "none")
    with TestClient(fakes.app()) as client:
        found = client.put("/api/llm", json={"choice": choice}).json()
    assert (found["active"], found["claude"]["logged_in"]) == (active, claude)


def test_no_endpoint_starts_a_claude_login(client, fakes):
    for method, path, body in [
        ("GET", "/api/llm", None), ("PUT", "/api/llm", {"choice": "claude"}),
        ("POST", "/api/llm/codex/login", None), ("DELETE", "/api/llm/codex/login", None),
        ("POST", "/api/llm/codex/logout", None), ("GET", "/api/health", None),
    ]:
        client.request(method, path, json=body)
    for path in ("/api/llm/claude/login", "/api/llm/claude", "/api/llm/claude/code"):
        assert client.post(path, json={"code": "x"}).status_code in (404, 405)
    assert [run["argv"] for run in fakes.runs("claude")] == [["auth", "status"]] * len(fakes.runs("claude"))
    assert not (fakes.claude_home / ".credentials.json").exists()


def test_a_slow_check_is_not_waited_for(fakes):
    def slow():
        time.sleep(5)
        return True, ""

    claude = types.SimpleNamespace(installed=lambda: True, check=slow)
    with TestClient(fakes.app(claude=claude)) as client:
        started = time.monotonic()
        found = status(client)
    assert time.monotonic() - started < 3
    assert found["claude"]["checking"] is True and found["claude"]["logged_in"] is False
