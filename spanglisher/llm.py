"""The one place that talks to an LLM.

Codex runs on the user's ChatGPT plan login and Claude Code on the user's Claude subscription, never on
an API key: the variables that lead to separate billing are removed from their environment, and a login
that is billed separately is refused. The web app can sign Codex in. Anthropic does not let an app relay a
Claude login or handle its credentials, so the user signs Claude Code in themselves, in a terminal, and
nothing here does more than ask `claude auth status`.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from .config import parse_parallel

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-6.2-sol"  # SPANGLISHER_CODEX_MODEL=default leaves the choice to Codex
DEFAULT_CLAUDE_MODEL = "sonnet"
LOGIN_HINT = ("Sign in under Settings in the web app, or run "
              "`docker compose exec -it spanglisher codex login --device-auth`.")
CLAUDE_LOGIN_COMMAND = "docker exec -it spanglisher claude auth login"  # container_name in compose.yaml
CLAUDE_LOGIN_HINT = f"Sign in as Settings in the web app shows: `{CLAUDE_LOGIN_COMMAND}`."
DEVICE_CODE_HINT = "Device code login may have to be enabled in ChatGPT's security settings."
STATUS_TTL_S = 60.0
LOGIN_TIMEOUT_S = 16 * 60.0  # the one-time code lasts 15 minutes
LOGIN_CODE_WAIT_S = 60.0  # for Codex to print it
_STATUS_TIMEOUT_S = 20.0
_KILL_GRACE_S = 5.0
_POLL_S = 0.2  # how soon a wait notices that the provider was stopped
_BILLED_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY")
_SECRET_ENV = ("JELLYFIN_API_KEY",)  # the CLIs have no use for it
# A subtitle is untrusted text and could tell the model to read the saved logins or the user's connected
# apps. Translating needs no tools, so the ones that reach files, the web or apps are off.
_CODEX_NO_TOOLS = (
    "features.shell_tool=false", "features.unified_exec=false", "features.apps=false",
    "features.plugins=false", "features.multi_agent=false", "features.image_generation=false",
    'web_search="disabled"',
)
_CLAUDE_BILLED_ENV = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
_CLAUDE_SUBSCRIPTION = ("claude.ai", "oauth_token")  # `authMethod` of `claude auth status`
_REJECTED_MODELS: set[tuple[str, str]] = set()  # (CODEX_HOME, model) that Codex would not use

# Matched against the error text of a failed run, in this order.
_NOT_LOGGED_IN = re.compile(
    r"not logged in|log ?out and sign in|sign in again|401 unauthorized|token (?:is |has )?expired",
    re.IGNORECASE)
_RATE_LIMITED = re.compile(
    r"usage limit|rate limit|quota exceeded|out of credits|too many requests|status:? 429", re.IGNORECASE)
_TRANSIENT = re.compile(
    r"stream disconnected|stream error|at capacity|overloaded|server error|bad gateway|service unavailable|"
    r"gateway time-?out|status:? 5\d\d|connection (?:reset|refused|closed|error)|error sending request|"
    r"timed out|network|temporar", re.IGNORECASE)
_RESET_HINT = re.compile(r"try again (at|in) ([^\n]+?)(?:\.(?=\s|$)|$)", re.IGNORECASE | re.MULTILINE)
# How Codex says it cannot use the model it was asked for. Only believed of a message that names that model.
_MODEL_REJECTED = re.compile(
    r"model is not supported|model .{0,100}?does not exist|model_not_found|model requires a newer version",
    re.IGNORECASE)

# The same for Claude Code, whose failed result may also carry an HTTP status.
_CLAUDE_NOT_LOGGED_IN = re.compile(
    r"not logged in|run /login|login expired|failed to authenticate|authentication_error|"
    r"oauth (?:access )?(?:token|session) (?:has )?(?:expired|been revoked|revoked)", re.IGNORECASE)
_CLAUDE_RATE_LIMITED = re.compile(
    r"hit your (?:[\w-]+ ){0,3}limit|(?:usage|session|weekly|rate) limit|out of (?:usage )?credits|"
    r"credit balance is too low|rejected \(429\)|too many requests", re.IGNORECASE)
_CLAUDE_TRANSIENT = re.compile(r"usually transient|api error: 5\d\d|econn|etimedout|fetch failed", re.IGNORECASE)
# "resets 3pm (Europe/Madrid)" or "resets Dec 28, 3:45pm", in this process's time zone.
_CLAUDE_RESET = re.compile(
    r"resets\s+(?:at\s+)?(?:(?P<month>[a-z]{3})[a-z]*\s+(?P<day>\d{1,2}),?\s+(?:(?P<year>\d{4}),?\s+)?(?:at\s+)?)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<half>[ap]m)\b", re.IGNORECASE)

# What `codex login --device-auth` prints.
_ESCAPES = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")  # colours and links
_URL = re.compile(r"https://\S+(?=\s)")  # a whole one only: more may be on its way
_ONE_TIME_CODE = re.compile(r"^[ \t]*([A-Z0-9]{4,8}(?:-[A-Z0-9]{4,8})+)[ \t]*\r?\n", re.MULTILINE)
_EXPIRY = re.compile(r"expires in (\d+) minutes", re.IGNORECASE)


class LLMError(Exception):
    """`retryable` means the same call can succeed later without anyone changing anything."""

    retryable = False

    def __init__(self, message: str, *, input_tokens: int = 0, output_tokens: int = 0):
        super().__init__(message)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        # Set by the pipeline when this error stops an episode part way.
        self.completed_windows: list[dict] = []
        self.windows_total = 0


class LLMTransient(LLMError):
    """Server or network trouble. The provider retries it with backoff."""

    retryable = True


class LLMNotLoggedIn(LLMError):
    pass


class LLMRateLimited(LLMError):
    """The plan's usage limit is reached. `reset_hint` is in Codex's words, such as "at 3:45 PM"."""

    retryable = True

    def __init__(self, message: str, *, reset_hint: str | None = None, **usage: int):
        super().__init__(message, **usage)
        self.reset_hint = reset_hint


class LLMTimeout(LLMError):
    retryable = True


class LLMBadOutput(LLMError):
    retryable = True


class LLMUnavailable(LLMError):
    """The pipeline gave up: the provider failed on several windows in a row. Worth another try later."""

    retryable = True


@dataclass(frozen=True)
class LLMResult:
    data: dict
    input_tokens: int = 0
    output_tokens: int = 0


class GlossProvider(Protocol):
    name: str
    parallel: int = 1  # how many complete() calls may run at once, each in a thread of its own

    def available(self) -> tuple[bool, str]:
        """(True, "") or (False, reason to show the user)."""
        ...

    def complete(self, prompt: str, schema: dict) -> LLMResult:
        """A JSON object that follows `schema`. Raises LLMError."""
        ...

    def stop(self, *, kill: bool = False) -> None:
        """The analysis is over: start no more calls, and with `kill` end the running ones."""


class _CliProvider(GlossProvider):
    """An LLM command line tool signed in with the user's own subscription.

    At most `parallel` runs at a time per login folder, `home`. A subclass says how to check the login,
    which environment the tool gets and how to make one call.
    """

    name = title = login_hint = ""

    def __init__(
        self,
        binary: str,
        home: Path | str,
        parallel: int,
        timeout: float,
        backoff: tuple[float, ...],
        sleep: Callable[[float], None] | None,
    ):
        self.binary = str(binary)
        self.home = Path(home).expanduser().resolve()
        self.parallel = parallel
        self.timeout = timeout
        self.backoff = tuple(backoff)
        self._closed = threading.Event()  # set by stop(): no more runs
        self._killed = threading.Event()  # ... and the running ones are ended
        self._sleep = sleep or self._closed.wait
        self._status: tuple[float, str, str] | None = None  # checked at, state, reason
        self._status_lock = threading.Lock()

    def installed(self) -> bool:
        return self._executable() is not None

    def available(self) -> tuple[bool, str]:
        state, reason = self._login_state()
        return state == "ok", reason

    def check(self) -> tuple[bool, str]:
        """`available()`, asked anew."""
        self.forget_status()
        return self.available()

    def forget_status(self) -> None:
        with self._status_lock:  # waits for a check under way, which may be out of date
            self._status = None

    def complete(self, prompt: str, schema: dict) -> LLMResult:
        state, reason = self._login_state()
        if state == "billed":
            raise LLMNotLoggedIn(reason)
        if state == "missing":
            raise LLMError(reason)
        try:
            for delay in self.backoff:
                try:
                    return self._attempt(prompt, schema)
                except LLMTransient:
                    self._sleep(delay)
            return self._attempt(prompt, schema)
        except LLMNotLoggedIn:
            # The status check only reads the stored login, so it can pass while the server rejects it.
            with self._status_lock:
                rejected = f"{self.title} rejected the login. {self.login_hint}"
                self._status = (time.monotonic(), "logged_out", rejected)
            raise

    def stop(self, *, kill: bool = False) -> None:
        """Start no more runs; with `kill` end the running ones too. There is no way back."""
        if kill:
            self._killed.set()
        self._closed.set()

    def _attempt(self, prompt: str, schema: dict) -> LLMResult:
        raise NotImplementedError

    def _check_login(self) -> tuple[str, str]:
        """(state, reason), the state "ok", "missing", "logged_out" or "billed" (never to be used)."""
        raise NotImplementedError

    def _env(self) -> dict[str, str]:
        raise NotImplementedError

    def _login_state(self) -> tuple[str, str]:
        with self._status_lock:  # one status check answers everyone who is waiting
            cached = self._status
            if cached and time.monotonic() - cached[0] < STATUS_TTL_S:
                return cached[1], cached[2]
            state, reason = self._check_login()
            self._status = (time.monotonic(), state, reason)
            return state, reason

    def _executable(self) -> str | None:
        found = shutil.which(self.binary)
        return os.path.abspath(found) if found else None  # the tool runs from another directory

    def _ask_cli(self, path: str, *arguments: str) -> subprocess.CompletedProcess[str]:
        """A short command, such as the login status, run in an empty folder."""
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"spanglisher-{self.name}-", ignore_cleanup_errors=True) as empty:
            return subprocess.run(
                [path, *arguments], cwd=empty, env=self._env(), stdin=subprocess.DEVNULL, capture_output=True,
                text=True, errors="replace", timeout=_STATUS_TIMEOUT_S, check=False)

    def _call(
        self,
        prompt: str,
        command: Callable[[Path, Path], list[str]],
        read: Callable[[int, Path, str, str], LLMResult],
    ) -> LLMResult:
        """One run in a folder of its own. `command(folder, work)` is what to run in the directory `work`,
        and `read(exit status, folder, stdout, stderr)` what came of it."""
        with _slot(self.home, self.parallel, self._closed, self.title) as lock, tempfile.TemporaryDirectory(
                prefix=f"spanglisher-{self.name}-", ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            work = root / "work"  # stays empty: the tools read instructions from where they run
            work.mkdir()
            prompt_file, stdout_file, stderr_file = root / "prompt.txt", root / "stdout", root / "stderr"
            prompt_file.write_text(prompt, encoding="utf-8")
            # Files instead of pipes, so a stray grandchild cannot hold the call open.
            with prompt_file.open("rb") as stdin, stdout_file.open("wb") as stdout, \
                    stderr_file.open("wb") as stderr:
                try:
                    # The tool holds the lock too, so it stays taken if this process is killed mid-call.
                    process = subprocess.Popen(
                        _tied_to_caller(command(root, work)), cwd=work, env=self._env(), stdin=stdin,
                        stdout=stdout, stderr=stderr, start_new_session=True, pass_fds=(lock,))
                except OSError as err:
                    raise LLMError(f"Could not start {self.title}: {err}") from None
                try:
                    returncode = self._wait(process)
                finally:
                    if process.poll() is None:
                        _kill_group(process)
                    # The run has ended: whatever it may have left running must not keep the lock.
                    fcntl.flock(lock, fcntl.LOCK_UN)
            return read(returncode, root, _read(stdout_file), _read(stderr_file))

    def _wait(self, process: subprocess.Popen) -> int:
        deadline = time.monotonic() + self.timeout
        while not self._killed.is_set():
            try:
                return process.wait(timeout=min(_POLL_S, max(0.0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise LLMTimeout(f"{self.title} did not answer within {self.timeout:g} s") from None
        raise LLMError("The analysis was stopped")


class CodexProvider(_CliProvider):
    """`codex exec` with structured output, on the ChatGPT plan login in CODEX_HOME."""

    name = "codex"
    title = "Codex"
    login_hint = LOGIN_HINT

    def __init__(
        self,
        binary: str | None = None,
        *,
        model: str | None = None,
        effort: str | None = None,
        parallel: int | None = None,
        codex_home: Path | str | None = None,
        timeout: float = 300.0,
        backoff: tuple[float, ...] = (5.0, 30.0),
        sleep: Callable[[float], None] | None = None,
    ):
        model = model or os.environ.get("SPANGLISHER_CODEX_MODEL") or DEFAULT_MODEL
        self.model = None if model == "default" else model  # None: no -m. Part of the cache key.
        self.effort = effort if effort is not None else os.environ.get("SPANGLISHER_CODEX_EFFORT") or "low"
        super().__init__(
            binary or os.environ.get("SPANGLISHER_CODEX_BIN") or "codex",
            codex_home or os.environ.get("CODEX_HOME") or Path.home() / ".codex",
            parse_parallel(os.environ.get("SPANGLISHER_CODEX_PARALLEL") if parallel is None else str(parallel)),
            timeout, backoff, sleep)

    def logout(self) -> None:
        """Sign Codex out. Raises LLMError."""
        path = self._executable()
        if path is None:
            raise LLMError("The Codex CLI is not installed")
        try:
            done = self._ask_cli(path, "logout")
        except (OSError, subprocess.TimeoutExpired) as err:
            raise LLMError(f"Codex could not sign out: {err}") from None
        finally:
            self.forget_status()
        if done.returncode:
            raise LLMError(f"Codex could not sign out (exit status {done.returncode})")

    def _attempt(self, prompt: str, schema: dict) -> LLMResult:
        """One run with the model, or without -m if Codex will not use it, now and from then on."""
        home = str(self.home)
        model = None if (home, self.model) in _REJECTED_MODELS else self.model
        try:
            return self._run(prompt, schema, model)
        except LLMError as error:
            if not (model and _rejects_model(str(error), model)):
                raise
            _REJECTED_MODELS.add((home, model))
            log.warning("Codex cannot use the model %s, so it chooses one itself: %s", model, error)
        return self._run(prompt, schema, None)

    def _check_login(self) -> tuple[str, str]:
        path = self._executable()
        if path is None:
            return "missing", f"Codex CLI not found ({self.binary}). Install it, then: {LOGIN_HINT}"
        try:
            done = self._ask_cli(path, "login", "status")
        except (OSError, subprocess.TimeoutExpired) as err:
            return "logged_out", f"`codex login status` failed: {err}"
        if done.returncode != 0:
            return "logged_out", f"Codex is not logged in. {LOGIN_HINT}"
        # An API key login also exits 0 ("API key configured - sk-..."), and it bills separately.
        if "api key" in f"{done.stdout}\n{done.stderr}".lower():
            return "billed", (
                "Codex is logged in with an API key, which is billed separately. "
                f"Run `codex logout`, or sign in again. {LOGIN_HINT}")
        return "ok", ""

    def _env(self) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key not in _BILLED_ENV + _SECRET_ENV}
        env["CODEX_HOME"] = str(self.home)
        return env

    # One `codex exec` call

    def _command(self, schema_file: Path, output_file: Path, work: Path, model: str | None) -> list[str]:
        command = [
            self._executable() or self.binary, "exec",
            "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--sandbox", "read-only", "--color", "never", "--json",
            "--output-schema", str(schema_file), "-o", str(output_file), "-C", str(work),
        ]
        for setting in _CODEX_NO_TOOLS:
            command += ["-c", setting]
        if model:
            command += ["-m", model]
        if self.effort:
            command += ["-c", f'model_reasoning_effort="{self.effort}"']
        return [*command, "-"]

    def _run(self, prompt: str, schema: dict, model: str | None) -> LLMResult:
        def command(root: Path, work: Path) -> list[str]:
            (root / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
            return self._command(root / "schema.json", root / "out.json", work, model)

        return self._call(prompt, command, lambda status, root, events, errors: _read_result(
            status, events, _read(root / "out.json"), errors))


class ClaudeProvider(_CliProvider):
    """`claude -p` with structured output, on the Claude subscription the user signed the CLI in with.

    This never signs in, and never reads the credentials file in CLAUDE_CONFIG_DIR.
    """

    name = "claude"
    title = "Claude"
    login_hint = CLAUDE_LOGIN_HINT

    def __init__(
        self,
        binary: str | None = None,
        *,
        model: str | None = None,
        effort: str | None = None,
        parallel: int | None = None,
        config_dir: Path | str | None = None,
        timeout: float = 300.0,
        backoff: tuple[float, ...] = (5.0, 30.0),
        sleep: Callable[[float], None] | None = None,
    ):
        self.model = model or os.environ.get("SPANGLISHER_CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL
        self.effort = effort if effort is not None else os.environ.get("SPANGLISHER_CLAUDE_EFFORT") or "low"
        value = os.environ.get("SPANGLISHER_CLAUDE_PARALLEL") if parallel is None else str(parallel)
        super().__init__(
            binary or os.environ.get("SPANGLISHER_CLAUDE_BIN") or "claude",
            config_dir or os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude",
            parse_parallel(value, "SPANGLISHER_CLAUDE_PARALLEL", 2),  # each run is larger than one of Codex
            timeout, backoff, sleep)

    def _attempt(self, prompt: str, schema: dict) -> LLMResult:
        def command(root: Path, work: Path) -> list[str]:
            arguments = [
                self._executable() or self.binary, "-p", "--output-format", "json",
                "--json-schema", json.dumps(schema), "--tools", "", "--safe-mode", "--strict-mcp-config",
                "--no-session-persistence", "--model", self.model,
            ]
            return [*arguments, "--effort", self.effort] if self.effort else arguments

        return self._call(prompt, command, lambda status, root, output, errors: _read_claude_result(
            status, output, errors))

    def _check_login(self) -> tuple[str, str]:
        path = self._executable()
        if path is None:
            return "missing", (
                f"Claude Code is not installed ({self.binary}). Build the image with WITH_CLAUDE=1, then sign "
                "in as Settings in the web app shows.")
        try:
            done = self._ask_cli(path, "auth", "status")
        except (OSError, subprocess.TimeoutExpired) as err:
            return "logged_out", f"`claude auth status` failed: {err}"
        status = _json_object(done.stdout)
        if status is None:
            return "logged_out", (
                f"`claude auth status` gave no answer (exit status {done.returncode}). {CLAUDE_LOGIN_HINT}")
        if status.get("loggedIn") is not True:
            return "logged_out", f"Claude is not logged in. {CLAUDE_LOGIN_HINT}"
        method = status.get("authMethod")
        if method not in _CLAUDE_SUBSCRIPTION:
            known = method if method in ("api_key", "api_key_helper", "third_party") else "an unknown method"
            return "billed", (
                f"Claude is signed in with {known}, not with a subscription, so it may be billed separately. "
                f"Run `docker exec -it spanglisher claude auth logout`. {CLAUDE_LOGIN_HINT}")
        return "ok", ""

    def _env(self) -> dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key not in _CLAUDE_BILLED_ENV + _SECRET_ENV}
        env["CLAUDE_CONFIG_DIR"] = str(self.home)
        return env


@dataclass
class _SignIn:
    """One run of `codex login`."""

    cancelled: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    state: str = "starting"  # starting, waiting, done or failed
    url: str | None = None
    code: str | None = None
    expires_at: float | None = None
    error: str | None = None


class CodexLogin:
    """`codex login --device-auth` for the web app: one sign-in at a time, followed by a thread of its
    own. That thread starts Codex and waits for it, so the kernel ends Codex if the thread dies.

    Of what Codex prints only the link and the one-time code are passed on, and none of it is logged.
    """

    def __init__(self, provider: CodexProvider, on_done: Callable[[tuple[bool, str]], None]):
        self.provider = provider
        self.on_done = on_done  # given the login status after Codex says it has signed in
        self._control = threading.Lock()  # start, cancel and close, one at a time
        self._lock = threading.Lock()  # the sign-in and its fields
        self._current: _SignIn | None = None
        self._closed = False

    def start(self) -> None:
        """Begin a sign-in, unless one is under way."""
        with self._control, self._lock:
            if self._closed or (self._current and self._current.state in ("starting", "waiting")):
                return
            sign_in = self._current = _SignIn()
            sign_in.thread = threading.Thread(
                target=self._run, args=(sign_in,), name="spanglisher-codex-login", daemon=True)
            sign_in.thread.start()

    def cancel(self) -> None:
        """End a sign-in and forget how it went. Codex is gone when this returns."""
        with self._control:
            self._cancel()

    def close(self) -> None:
        with self._control:
            self._closed = True
            self._cancel()

    def status(self) -> dict | None:
        with self._lock:
            sign_in = self._current
            if sign_in is None:
                return None
            expires = sign_in.expires_at
            left = None if expires is None else max(0, round(expires - time.monotonic()))
            return {"state": sign_in.state, "url": sign_in.url, "code": sign_in.code, "expires_in_s": left,
                    "error": sign_in.error}

    def _cancel(self) -> None:
        with self._lock:
            sign_in, self._current = self._current, None
        if sign_in:
            sign_in.cancelled.set()
            sign_in.thread.join(2 * _KILL_GRACE_S + _STATUS_TIMEOUT_S)

    def _run(self, sign_in: _SignIn) -> None:
        try:
            error = self._sign_in(sign_in)
        except Exception:  # shown in the web app
            log.exception("the Codex sign-in broke")
            error = "The sign-in broke; see the server log."
        if error:
            log.warning("the Codex sign-in failed: %s", error)
        with self._lock:
            sign_in.url = sign_in.code = sign_in.expires_at = None
            sign_in.state, sign_in.error = ("failed", error) if error else ("done", None)

    def _sign_in(self, sign_in: _SignIn) -> str | None:
        """What went wrong, or None once the login status confirms a ChatGPT login."""
        path = self.provider._executable()
        if path is None:
            return "The Codex CLI is not installed."
        with tempfile.TemporaryDirectory(prefix="spanglisher-login-", ignore_cleanup_errors=True) as tmp:
            work, output = Path(tmp) / "work", Path(tmp) / "output"  # a private folder: the output has the code
            work.mkdir()
            try:
                self.provider.home.mkdir(mode=0o700, parents=True, exist_ok=True)
                with output.open("wb") as printed:
                    process = subprocess.Popen(
                        _tied_to_caller([path, "login", "--device-auth"]), cwd=work, env=self.provider._env(),
                        stdin=subprocess.DEVNULL, stdout=printed, stderr=subprocess.STDOUT,
                        start_new_session=True)
            except OSError as err:
                return f"Could not start the Codex sign-in: {err.strerror}."
            try:
                error = self._follow(sign_in, process, output)
            finally:
                if process.poll() is None:
                    _kill_group(process)
        if error or process.returncode != 0:  # without an error: cancelled
            return error
        ok, reason = self.provider.check()
        self.on_done((ok, reason))
        return None if ok else reason

    def _follow(self, sign_in: _SignIn, process: subprocess.Popen, output: Path) -> str | None:
        """Publish the link and code Codex prints, then wait for the approval."""
        started = time.monotonic()
        while not sign_in.cancelled.is_set():
            try:
                status = process.wait(timeout=_POLL_S)
            except subprocess.TimeoutExpired:
                status = None
            if status == 0:
                return None
            if status is not None:
                return f"Codex could not sign in (exit status {status}). {DEVICE_CODE_HINT}"
            if sign_in.state == "starting" and (shown := _device_code(_read(output))):
                url, code, minutes = shown
                with self._lock:
                    sign_in.url, sign_in.code, sign_in.state = url, code, "waiting"
                    sign_in.expires_at = time.monotonic() + minutes * 60
            waited = time.monotonic() - started
            if waited > LOGIN_TIMEOUT_S:
                return f"The sign-in was not approved in time. Start again. {DEVICE_CODE_HINT}"
            if sign_in.state == "starting" and waited > LOGIN_CODE_WAIT_S:
                return f"Codex showed no sign-in link and code. {DEVICE_CODE_HINT}"
        return None


def _device_code(output: str) -> tuple[str, str, int] | None:
    """(link, one-time code, minutes it lasts) from what `codex login --device-auth` has printed."""
    text = _ESCAPES.sub("", output)
    url = next((found for found in _URL.findall(text) if _is_sign_in_url(found)), None)
    code = _ONE_TIME_CODE.search(text)
    if url is None or code is None:
        return None
    minutes = _EXPIRY.search(text)
    return url, code[1], int(minutes[1]) if minutes else 15


def _is_sign_in_url(url: str) -> bool:
    """Only OpenAI's own sign-in page is passed on to the web app."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and parts.netloc.lower() == "auth.openai.com"


@contextmanager
def _slot(home: Path, count: int, closed: threading.Event, title: str) -> Iterator[int]:
    """One of `count` places for a run with the login in `home`: a lock on one of that many files.

    Every job and process shares the places, which bounds how many use that login (Codex writes refreshed
    tokens back into auth.json). Yields the descriptor of the lock file, for the tool to inherit, so that
    one which outlives its caller keeps its place.
    """
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    while not closed.is_set():
        for number in range(count):
            with (home / f"spanglisher-{number}.lock").open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield handle.fileno()
                return
        closed.wait(_POLL_S)
    raise LLMError(f"The analysis is stopping, so {title} was not asked")


def _tied_to_caller(command: list[str]) -> list[str]:
    """`command`, to be ended by the kernel if the thread that starts it dies, even by SIGKILL.

    setpriv sets the parent-death signal and then execs the command. Doing that in a preexec_fn is
    not safe in a process with threads.
    """
    setpriv = shutil.which("setpriv")  # util-linux
    return [setpriv, "--pdeathsig", "TERM", "--", *command] if setpriv else command


def _kill_group(process: subprocess.Popen) -> None:
    """The npm `codex` is a node wrapper around the real binary, so the whole group has to go."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=_KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            pass
    process.wait()


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _json_object(text: str) -> dict | None:
    """The JSON object in a tool's output, which may have warnings around it."""
    try:
        data = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _rejects_model(message: str, model: str) -> bool:
    return model.lower() in message.lower() and bool(_MODEL_REJECTED.search(message))


def _read_result(returncode: int, events: str, output: str, stderr: str) -> LLMResult:
    usage = {"input_tokens": 0, "output_tokens": 0}
    failed: str | None = None
    errors: list[str] = []
    for line in events.split("\n"):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "turn.completed" and isinstance(event.get("usage"), dict):
            for key in usage:
                usage[key] += int(event["usage"].get(key) or 0)
        elif kind == "turn.failed":
            error = event.get("error")
            failed = str((error.get("message") if isinstance(error, dict) else error) or "turn failed")
        elif kind == "error":  # also used for reconnects inside a turn that then succeeds
            errors.append(str(event.get("message") or ""))
        elif (kind == "item.completed" and isinstance(event.get("item"), dict)
              and event["item"].get("type") == "error"):
            errors.append(str(event["item"].get("message") or ""))

    text = output.strip()
    if returncode == 0 and failed is None:
        if text:
            try:
                data = json.loads(text)
            except ValueError as err:
                raise LLMBadOutput(f"Codex returned invalid JSON: {err}", **usage) from None
            if not isinstance(data, dict):
                raise LLMBadOutput("Codex returned JSON that is not an object", **usage)
            return LLMResult(data, **usage)
        if not errors:
            raise LLMBadOutput("Codex returned no final message", **usage)

    reported = [message for message in (failed, errors[-1] if errors else None) if message]
    if not reported:
        lines = [line.strip() for line in stderr.split("\n")]
        reported = [" ".join(line for line in lines if line and not line.startswith("WARNING"))]
    detail = " | ".join(dict.fromkeys(reported)).strip() or f"Codex exited with status {returncode}"
    raise _typed_error(detail, usage)


def _short(detail: str) -> str:
    return detail if len(detail) <= 600 else f"{detail[:600]}..."


def _typed_error(detail: str, usage: dict[str, int]) -> LLMError:
    message = _short(detail)
    if _NOT_LOGGED_IN.search(detail):
        return LLMNotLoggedIn(f"{message} ({LOGIN_HINT})", **usage)
    if _RATE_LIMITED.search(detail):
        hint = _RESET_HINT.search(detail)
        reset_hint = f"{hint[1].lower()} {hint[2].strip()}" if hint else None
        return LLMRateLimited(message, reset_hint=reset_hint, **usage)
    if _TRANSIENT.search(detail):
        return LLMTransient(message, **usage)
    return LLMError(message, **usage)


def _read_claude_result(returncode: int, output: str, stderr: str) -> LLMResult:
    """What `claude -p --output-format json` printed."""
    result = _json_object(output)
    if result is None:
        if returncode == 0:
            raise LLMBadOutput("Claude returned no JSON result")
        lines = [line.strip() for line in f"{stderr}\n{output}".split("\n") if line.strip()]
        raise _claude_error(" ".join(lines) or f"Claude exited with status {returncode}", None, {})

    used = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    read = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    usage = {"input_tokens": sum(int(used.get(key) or 0) for key in read),
             "output_tokens": int(used.get("output_tokens") or 0)}
    if result.get("is_error"):  # first: the subtype says "success" even for a failed call
        if result.get("subtype") == "error_max_structured_output_retries":
            raise LLMBadOutput("Claude did not produce the required JSON", **usage)
        errors = result.get("errors")
        detail = (result.get("result") or (" | ".join(map(str, errors)) if isinstance(errors, list) else "")
                  or result.get("api_error") or result.get("subtype")
                  or f"Claude exited with status {returncode}")
        raise _claude_error(str(detail), result.get("api_error_status"), usage)
    data = result.get("structured_output")
    if not isinstance(data, dict):
        raise LLMBadOutput("Claude returned no structured output", **usage)
    return LLMResult(data, **usage)


def _claude_error(detail: str, status: object, usage: dict[str, int]) -> LLMError:
    message = _short(detail)
    status = status if isinstance(status, int) else 0
    if status == 401 or _CLAUDE_NOT_LOGGED_IN.search(detail):
        return LLMNotLoggedIn(f"{message} ({CLAUDE_LOGIN_HINT})", **usage)
    if status == 429 or _CLAUDE_RATE_LIMITED.search(detail):
        return LLMRateLimited(message, reset_hint=_claude_reset_hint(detail), **usage)
    if status >= 500 or _TRANSIENT.search(detail) or _CLAUDE_TRANSIENT.search(detail):
        return LLMTransient(message, **usage)
    return LLMError(message, **usage)


def _claude_reset_hint(detail: str) -> str | None:
    """Claude's reset time in the words of Codex, which the job queue reads."""
    found = _CLAUDE_RESET.search(detail)
    if not found:
        return None
    clock = f"{found['hour']}:{found['minute'] or '00'} {found['half'].upper()}"
    if not found["month"]:
        return f"at {clock}"
    year = f" {found['year']}" if found["year"] else ""
    return f"at {found['month']} {found['day']},{year} {clock}"
