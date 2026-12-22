"""Background work: analyze episodes one at a time, and write glossed subtitles.

The analysis runs in a short-lived child process (`python -m spanglisher.cli _analyze`), so the memory spaCy
needs is given back and the always-on server never imports it. Job states are saved to disk, so a restart
resumes the queue. Modules that do the language work are imported only when used.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel

from .config import PROVIDERS, Config
from .jellyfin import JellyfinError
from .library import Library, LibraryEpisode, glossed_target, inside, readable, split_language
from .models import Bundle, EpisodeInfo

log = logging.getLogger(__name__)

LOGIN_INSTRUCTION = "Then analyze the episode again."  # the reason before it says how to sign in
EVENT_PREFIX = "@@spanglisher "
MAX_RETRY_S = 6 * 3600.0
MAX_DATED_S = 8 * 86400.0  # a reset with a date is waited for in one go; the weekly limit is 7 days
POLL_S = 60.0  # waits stop during suspend and miss clock changes, so look at the time of day again
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
# "at 3:45 PM", or for another day "at Dec 28th, 2026 3:45 PM"
_RESET_AT = re.compile(
    r"at (?:(?P<month>[a-z]{3})[a-z]* (?P<day>\d{1,2})(?:st|nd|rd|th)?,? (?:(?P<year>\d{4}),? )?(?:at )?)?"
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<half>am|pm)?\.?"
)
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def module(name: str):
    """A spanglisher module, imported on first use (several need spaCy or are slow to load)."""
    return importlib.import_module(f"spanglisher.{name}")


def write_atomic(path: Path, text: str, *, mkdir: bool = False, mode: int = 0o644) -> None:
    """Replace `path` in one step, readable by other users (the media server reads our subtitles) unless
    `mode` says otherwise."""
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".spanglisher-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        with contextlib.suppress(OSError):  # some network shares refuse chmod
            os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


class BundleStore:
    def __init__(self, directory: Path):
        self.directory = directory

    def path(self, episode_id: str) -> Path:
        if not _SAFE_ID.fullmatch(episode_id):
            raise ValueError(f"unsafe episode id {episode_id!r}")
        return self.directory / f"{episode_id}.json"

    def mtime_ns(self, episode_id: str) -> int | None:
        try:
            return self.path(episode_id).stat().st_mtime_ns
        except (OSError, ValueError):
            return None

    def exists(self, episode_id: str) -> bool:
        return self.mtime_ns(episode_id) is not None

    def load(self, episode_id: str) -> Bundle | None:
        try:
            return Bundle.model_validate_json(self.path(episode_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            log.warning("cannot read the bundle of %s: %s", episode_id, error)
            return None

    def save(self, episode_id: str, bundle: Bundle) -> None:
        write_atomic(self.path(episode_id), bundle.model_dump_json(), mkdir=True)


# Analysis, in this process or a child


class AnalysisFailed(Exception):
    """`kind`: rate_limited, unavailable, not_logged_in, no_subtitle, no_video, lexicon, llm, crash,
    gone or error. `completed` of `total` LLM windows were finished (and cached) before it stopped."""

    def __init__(self, kind: str, message: str, retry_after: float | None = None, *,
                 completed: int = 0, total: int = 0, dated: bool = False):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retry_after = retry_after
        self.dated = dated  # retry_after comes from a reset date, not from guessing
        self.completed = completed
        self.total = total


class AnalysisRequest(BaseModel):
    episode: EpisodeInfo
    video_path: str | None = None
    subtitle_path: str | None = None  # set when there is no video
    english_path: str | None = None  # instead of looking for an English subtitle
    lexicon_path: str
    work_dir: str
    provider: str = "auto"
    glossary_path: str | None = None
    cache_dir: str | None = None  # finished LLM windows, so a retry does not pay for them again
    output_path: str


Progress = Callable[[int, int], None]
Runner = Callable[[AnalysisRequest, Progress], Bundle]


def retry_after_seconds(hint: str | None, now: datetime | None = None) -> float | None:
    """Seconds until Codex's "try again" time: "in 2 days 3 hours", "at 3:45 PM" or
    "at Dec 28th, 2026 3:45 PM". None if there is no such time, or the date has passed."""
    hint = (hint or "").strip().lower()
    if hint.startswith("in "):
        units = {"d": 86400, "h": 3600, "m": 60, "s": 1}
        found = re.findall(r"(\d+)\s*(d(?:ay)?s?|h(?:ou)?r?s?|m(?:in(?:ute)?)?s?|s(?:ec(?:ond)?)?s?)\b", hint)
        return float(sum(int(number) * units[unit[0]] for number, unit in found)) or None
    clock = _RESET_AT.fullmatch(hint)
    if not clock:
        return None
    hour, minute = int(clock["hour"]), int(clock["minute"])
    if clock["half"]:
        hour = hour % 12 + (12 if clock["half"] == "pm" else 0)
    if hour > 23 or minute > 59:
        return None
    now = now or datetime.now()
    if not clock["month"]:
        then = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if then <= now:
            then += timedelta(days=1)
    else:
        try:
            month = _MONTHS.index(clock["month"]) + 1
            then = datetime(int(clock["year"] or now.year), month, int(clock["day"]), hour, minute)
            if not clock["year"] and then < now - timedelta(days=1):
                then = then.replace(year=now.year + 1)
        except ValueError:  # no such month or day
            return None
        if then <= now:
            return None
    return then.timestamp() - now.timestamp()


def _names_a_date(hint: str | None) -> bool:
    found = _RESET_AT.fullmatch((hint or "").strip().lower())
    return bool(found and found["month"])


def describe_failure(error: BaseException) -> AnalysisFailed:
    """Sort an exception by name, so this module need not import the modules that raise it."""
    if isinstance(error, AnalysisFailed):
        return error
    names = {cls.__name__ for cls in type(error).__mro__}
    message = str(error) or type(error).__name__
    windows = {
        "completed": len(getattr(error, "completed_windows", None) or []),
        "total": getattr(error, "windows_total", 0),
    }
    if "LLMRateLimited" in names:
        hint = getattr(error, "reset_hint", None)
        wait = retry_after_seconds(hint)
        dated = wait is not None and _names_a_date(hint)
        return AnalysisFailed("rate_limited", message, wait, dated=dated, **windows)
    if "LLMUnavailable" in names:
        return AnalysisFailed("unavailable", message, **windows)
    for name, kind in (
        ("LLMNotLoggedIn", "not_logged_in"),
        ("NoSubtitleError", "no_subtitle"),
        ("LexiconMissing", "lexicon"),
        ("LLMError", "llm"),
    ):
        if name in names:
            return AnalysisFailed(kind, message)
    return AnalysisFailed("error", f"{type(error).__name__}: {message}")


def stored_choice(config: Config) -> str | None:
    """The provider chosen in the web app, if one was."""
    try:
        choice = json.loads(config.llm_path.read_text(encoding="utf-8"))["provider"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as error:
        log.warning("ignoring %s, which cannot be read: %s", config.llm_path, error)
        return None
    return choice if choice in PROVIDERS else None


def provider_choice(config: Config) -> str:
    """What the web app chose, else SPANGLISHER_PROVIDER."""
    return stored_choice(config) or config.provider


def save_choice(config: Config, choice: str) -> None:
    write_atomic(config.llm_path, json.dumps({"provider": choice}), mkdir=True)


def make_provider(choice: str) -> tuple[object | None, str | None]:
    """(provider, warning). No provider means dictionary mode. "auto" is Codex when it is logged in,
    else Claude when it is installed and logged in."""
    if choice == "dictionary":
        return None, None
    llm = module("llm")
    reasons = []
    for name, make in (("codex", llm.CodexProvider), ("claude", llm.ClaudeProvider)):
        if choice not in ("auto", name):
            continue
        provider = make()
        if choice == "auto" and name == "claude" and not provider.installed():
            continue  # optional: not worth a word
        ok, reason = provider.available()
        if ok:
            return provider, None
        if choice == name:
            raise AnalysisFailed("not_logged_in", reason)
        reasons.append(f"{name.title()} is not available: {reason}")
    return None, f"There is no English and glosses are from the dictionary. {' '.join(reasons)}"


def _spare_claude() -> object | None:
    provider = module("llm").ClaudeProvider()
    return provider if provider.installed() and provider.available()[0] else None


def load_glossary(path: str | Path | None) -> dict[str, str]:
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()}
    except (OSError, ValueError, AttributeError):
        return {}


def english_beside(subtitle: Path) -> Path | None:
    """The English subtitle that goes with a Spanish one that has no video."""
    name = split_language(subtitle.stem)[0]
    candidates = (subtitle.with_name(f"{name}.{end}") for end in ("en.srt", "eng.srt", "en.vtt", "en.ass"))
    return next((c for c in candidates if c != subtitle and c.is_file()), None)


def run_analysis(request: AnalysisRequest, progress: Progress) -> Bundle:
    """Read the subtitles of one episode and analyze them. Loads spaCy."""
    subs = module("subs")
    warnings: list[str] = []
    english = None
    english_path = Path(request.english_path) if request.english_path else None
    if request.subtitle_path:
        cues = subs.load(Path(request.subtitle_path))
        english_path = english_path or english_beside(Path(request.subtitle_path))
    else:
        media = module("media")
        video, workdir = Path(request.video_path or ""), Path(request.work_dir) / "subs"
        cues = subs.load(media.find_spanish_subtitle(video, workdir).path)
        if not english_path:
            try:
                source = media.find_english_subtitle(video, workdir)
                english = subs.load(source.path) if source else None
            except Exception as error:  # noqa: BLE001 - it is only context for the translation
                warnings.append(f"The English subtitle could not be read: {error}")
    if english_path:
        english = subs.load(english_path)
    if not cues:
        raise AnalysisFailed("no_subtitle", "The Spanish subtitle has no dialogue")
    lexicon = module("lexicon").Lexicon(Path(request.lexicon_path))
    provider, warning = make_provider(request.provider)
    if warning:
        warnings.append(warning)
    pipeline = module("pipeline")

    def analyze(chosen) -> Bundle:
        return pipeline.analyze_episode(
            cues,
            request.episode,
            lexicon,
            chosen,
            series_glossary=load_glossary(request.glossary_path) or None,
            english_context=english,
            progress=progress,
            cache_dir=Path(request.cache_dir) if request.cache_dir else None,
        )

    while True:
        try:
            bundle = analyze(provider)
            break
        except Exception as error:
            # With "auto", a login that fails before any work is done is the same as no login.
            if (
                request.provider != "auto"
                or provider is None
                or describe_failure(error).kind != "not_logged_in"
                or getattr(error, "completed_windows", None)
            ):
                raise
            spare = _spare_claude() if provider.name == "codex" else None
            outcome = "Claude is used instead" if spare else "there is no English"
            warnings.append(f"{provider.name.title()} rejected the login, so {outcome}: {error}")
            provider = spare
    analysis = bundle.analysis
    if analysis.windows_total and analysis.windows_failed == analysis.windows_total:
        warnings.insert(0, (
            f"The LLM failed on every part ({analysis.windows_failed} of {analysis.windows_total}): there is "
            "no English and every gloss is from the dictionary. Analyze the episode again to retry."
        ))
    analysis.warnings.extend(warnings)
    return bundle


def analyze_child(request_path: Path) -> int:
    """The child side of SubprocessRunner: events on stdout, everything else on stderr."""
    events = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # stray prints cannot corrupt the events
    sys.stdout = sys.stderr

    def emit(**event) -> None:
        events.write(f"{EVENT_PREFIX}{json.dumps(event)}\n")
        events.flush()

    # Exit through `finally` blocks, which is what stops a running codex.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        request = AnalysisRequest.model_validate_json(request_path.read_text(encoding="utf-8"))
        bundle = run_analysis(request, lambda done, total: emit(event="progress", done=done, total=total))
        write_atomic(Path(request.output_path), bundle.model_dump_json(), mkdir=True)
    except Exception as error:  # noqa: BLE001 - reported to the parent
        traceback.print_exc()
        failure = describe_failure(error)
        emit(event="error", kind=failure.kind, message=failure.message, retry_after=failure.retry_after,
             completed=failure.completed, total=failure.total, dated=failure.dated)
        return 1
    return 0


def _signal_group(process: subprocess.Popen, number: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, number)


class SubprocessRunner:
    def __init__(self, command: Sequence[str] | None = None, *, timeout_s: float = 4 * 3600):
        self.command = list(command or [sys.executable, "-m", "spanglisher.cli", "_analyze"])
        self.timeout_s = timeout_s
        self._process: subprocess.Popen | None = None

    def __call__(self, request: AnalysisRequest, progress: Progress) -> Bundle:
        output = Path(request.output_path)
        request_file, log_file = output.with_suffix(".request.json"), output.with_suffix(".log")
        write_atomic(request_file, request.model_dump_json(), mkdir=True)
        output.unlink(missing_ok=True)
        failure = None
        expired = threading.Event()
        # The child talks to Codex, never to Jellyfin: it does not need that key.
        environment = {k: v for k, v in os.environ.items() if k != "JELLYFIN_API_KEY"}
        with log_file.open("wb") as stderr:
            process = self._process = subprocess.Popen(
                [*self.command, str(request_file)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=stderr, encoding="utf-8", errors="replace", start_new_session=True, env=environment,
            )

            def expire() -> None:
                expired.set()
                _signal_group(process, signal.SIGKILL)

            watchdog = threading.Timer(self.timeout_s, expire)
            watchdog.daemon = True
            watchdog.start()
            try:
                for line in process.stdout:
                    if not line.startswith(EVENT_PREFIX):
                        continue
                    event = json.loads(line[len(EVENT_PREFIX) :])
                    if event["event"] == "progress":
                        progress(event["done"], event["total"])
                    elif event["event"] == "error":
                        failure = AnalysisFailed(
                            event["kind"], event["message"], event.get("retry_after"),
                            completed=event.get("completed", 0), total=event.get("total", 0),
                            dated=event.get("dated", False),
                        )
                code = process.wait()
            finally:
                watchdog.cancel()
                if process.poll() is None:
                    _signal_group(process, signal.SIGKILL)
                    process.wait()
                process.stdout.close()
                self._process = None
        if failure:
            raise failure
        if expired.is_set():
            hours = self.timeout_s / 3600
            raise AnalysisFailed("crash", f"The analysis took more than {hours:g} hours and was stopped")
        if code != 0:
            raise AnalysisFailed("crash", self._crash_message(code, log_file))
        try:
            bundle = Bundle.model_validate_json(output.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise AnalysisFailed("crash", f"The analysis left no result: {error}") from error
        output.unlink(missing_ok=True)
        request_file.unlink(missing_ok=True)
        return bundle

    @staticmethod
    def _crash_message(code: int, log_file: Path) -> str:
        if code == -signal.SIGKILL:
            return "The analysis process was killed, probably because memory ran out"
        tail = log_file.read_text(encoding="utf-8", errors="replace").strip()[-300:]
        return f"The analysis process failed (exit {code}). {tail}"

    def stop(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        _signal_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _signal_group(process, signal.SIGKILL)


# The dictionary, which `serve` builds when it is not there


class LexiconBuilder:
    """Builds a missing dictionary in a child process, which keeps the memory it needs out of the server,
    and tries again after a failure."""

    def __init__(self, path: Path, command: Sequence[str] | None = None, *, retry_s: float = 600.0):
        self.path = path
        self.command = list(command or [sys.executable, "-m", "spanglisher.cli", "_build-lexicon"])
        self.retry_s = retry_s
        self._state: tuple[str, str | None] = ("missing", None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread or self.path.is_file():
            return
        self._state = ("building", None)
        self._thread = threading.Thread(target=self._work, name="spanglisher-lexicon", daemon=True)
        self._thread.start()

    def state(self) -> tuple[str, str | None]:
        """("ready", "building", "failed" or "missing", why it failed)."""
        return ("ready", None) if self.path.is_file() else self._state

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)

    def _work(self) -> None:
        while not self.path.is_file():
            self._state = ("building", None)
            error = self._build()
            if self._stop.is_set() or self.path.is_file():
                return
            error = error or "The build left no dictionary"
            self._state = ("failed", error)
            log.warning("no dictionary, trying again in %g minutes: %s", self.retry_s / 60, error)
            if self._stop.wait(self.retry_s):
                return

    def _build(self) -> str | None:
        """One run of the builder. Returns why it failed."""
        environment = {k: v for k, v in os.environ.items() if k != "JELLYFIN_API_KEY"}
        with tempfile.TemporaryFile() as said:  # why it failed; its progress goes to the server log
            try:
                process = subprocess.Popen(
                    [*self.command, str(self.path)], stdin=subprocess.DEVNULL, stdout=said, env=environment,
                    start_new_session=True)
            except OSError as error:
                return f"The build could not be started: {error}"
            try:
                while process.poll() is None and not self._stop.wait(0.2):
                    pass
            finally:
                if process.poll() is None:  # the dictionary is only renamed into place when complete
                    _signal_group(process, signal.SIGKILL)
                    process.wait()
            if process.returncode == 0:
                return None
            if process.returncode == -signal.SIGKILL:
                return "The build was killed, probably because memory ran out"
            said.seek(0)
            lines = said.read().decode("utf-8", "replace").strip().splitlines()
            return lines[-1][:300] if lines else f"The build failed (exit status {process.returncode})"


# Writing the glossed subtitle


class Publisher:
    """Renders an episode for the viewer and puts the .srt where the player finds it."""

    def __init__(self, library: Library, out_dir: Path, render: Callable[[Bundle], str]):
        self.library = library
        self.out_dir = out_dir
        self.render = render
        self._lock = threading.Lock()  # one writer at a time, so an older rendering never wins

    def publish(self, episode: LibraryEpisode, bundle: Bundle) -> list[str]:
        """Write the glossed subtitle and return what the viewer should be told about it."""
        with self._lock:
            text = self.render(bundle)
            target = glossed_target(episode)
            if inside(target, self.library.media_roots):
                try:
                    if target.is_file() and target.read_bytes() == text.encode("utf-8"):
                        return []
                    write_atomic(target, text)
                except OSError as error:
                    problem = f"{target.parent} cannot be written ({error.strerror or error})"
                else:
                    try:
                        self.library.subtitle_written(episode.id)
                    except JellyfinError as error:
                        return [f"Jellyfin was not asked to rescan the episode: {error}"]
                    return []
            else:
                real = os.path.realpath(target.parent)  # symlinks may lead out of the media folders
                problem = f"{real} is not in a media folder (SPANGLISHER_PATH_MAP, SPANGLISHER_MEDIA)"
            fallback = self.out_dir / episode.id / target.name
            write_atomic(fallback, text, mkdir=True)
            return [f"The glossed subtitle is in {fallback}, not beside the video: {problem}"]


# The queue


@dataclass
class Job:
    status: str = "queued"  # queued, analyzing, ready or error
    progress: float = 0.0
    error: str | None = None  # why it failed, or why it is waiting
    force: bool = False
    attempts: int = 0  # rate limited this often
    outages: int = 0  # the LLM was unavailable this often
    stalls: int = 0  # ... of which this many in a row without finishing more windows
    completed: int = 0  # most LLM windows finished so far
    interrupted: int = 0  # the service stopped while it ran
    not_before: float = 0.0
    queued_at: float = 0.0
    translated: bool | None = None
    warnings: list[str] = field(default_factory=list)


class Jobs:
    def __init__(
        self,
        config: Config,
        library: Library,
        bundles: BundleStore,
        publisher: Publisher,
        runner: Runner | None = None,
        *,
        retry_s: tuple[float, float] = (60.0, 1800.0),
        max_attempts: int = 100,
        outage_retry_s: tuple[float, float] = (120.0, 1800.0),
        max_stalls: int = 5,
    ):
        self.config = config
        self.library = library
        self.bundles = bundles
        self.publisher = publisher
        self.runner = runner or SubprocessRunner()
        self.retry_s = retry_s
        self.max_attempts = max_attempts
        self.outage_retry_s = outage_retry_s
        self.max_stalls = max_stalls
        self._cond = threading.Condition()
        self._jobs: dict[str, Job] = {}
        self._paused_until = 0.0  # one plan, one limit: nothing else starts while waiting
        self._thread: threading.Thread | None = None
        self._active: str | None = None
        self._stopping = False
        self._load()

    # state

    def _load(self) -> None:
        path = self.config.jobs_path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            known = {f.name for f in fields(Job)}
            jobs = {i: Job(**{k: v for k, v in raw.items() if k in known}) for i, raw in data["jobs"].items()}
            self._paused_until = min(float(data.get("paused_until", 0.0)), time.time() + MAX_DATED_S)
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            log.warning("starting with an empty queue, %s cannot be read: %s", path, error)
            return
        for job in jobs.values():
            if job.status == "analyzing":
                job.interrupted += 1
                job.status = "queued"
                if job.interrupted > 2:
                    job.status = "error"
                    job.error = "The service stopped during this analysis three times (out of memory?)"
        self._jobs = jobs

    def _save(self) -> None:
        data = {"paused_until": self._paused_until, "jobs": {i: asdict(j) for i, j in self._jobs.items()}}
        try:
            write_atomic(self.config.jobs_path, json.dumps(data), mkdir=True)
        except OSError as error:
            log.warning("cannot save the job states: %s", error)

    def _status(self, episode_id: str) -> str:
        job = self._jobs.get(episode_id)
        if job is None:
            return "ready" if self.bundles.exists(episode_id) else "new"
        return "new" if job.status == "ready" and not self.bundles.exists(episode_id) else job.status

    def busy(self) -> bool:
        """Whether an analysis is running."""
        with self._cond:
            return self._active is not None

    def state(self, episode_id: str) -> Job:
        """A copy of the job, with status "new" or "ready" for episodes that never had one here."""
        with self._cond:
            job = self._jobs.get(episode_id) or Job()
            return replace(job, status=self._status(episode_id), warnings=list(job.warnings))

    def set_warnings(self, episode_id: str, warnings: list[str]) -> None:
        with self._cond:
            job = self._jobs.get(episode_id)
            if job is None:
                if not warnings:
                    return
                job = self._jobs[episode_id] = Job(status="ready", progress=1.0)
            if job.warnings != warnings:
                job.warnings = warnings
                self._save()

    def submit(self, episode_id: str, *, force: bool = False) -> str:
        """Queue an episode unless it is done or waiting already. Returns its status."""
        with self._cond:
            status = self._status(episode_id)
            if status == "analyzing" or (status == "ready" and not force):
                return status
            if status == "queued":
                if force:  # try now instead of waiting out a rate limit
                    self._jobs[episode_id].not_before = self._paused_until = 0.0
            else:
                self._jobs[episode_id] = Job(force=force, queued_at=time.time())
            self._save()
            self._cond.notify_all()
            return "queued"

    # worker

    def start(self) -> None:
        with self._cond:
            if self._thread:
                return
            self._stopping = False
            self._thread = threading.Thread(target=self._work, name="spanglisher-jobs", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
            thread = self._thread
        stop_runner = getattr(self.runner, "stop", None)
        deadline = time.monotonic() + 15
        while thread and thread.is_alive() and time.monotonic() < deadline:
            if stop_runner:  # again and again: the child may not have started at the first try
                stop_runner()
            thread.join(timeout=0.2)
        self._thread = None

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Wait until nothing runs or is ready to run."""
        with self._cond:
            return self._cond.wait_for(lambda: self._active is None and self._next() is None, timeout)

    def _next(self) -> str | None:
        now = time.time()
        if now < self._paused_until:
            return None
        ready = [
            (job.queued_at, episode_id)
            for episode_id, job in self._jobs.items()
            if job.status == "queued" and job.not_before <= now
        ]
        return min(ready)[1] if ready else None

    def _delay(self) -> float | None:
        times = [max(j.not_before, self._paused_until) for j in self._jobs.values() if j.status == "queued"]
        return min(max(0.01, min(times) - time.time()), POLL_S) if times else None

    def _work(self) -> None:
        while True:
            with self._cond:
                while not self._stopping and (episode_id := self._next()) is None:
                    self._cond.wait(self._delay())
                if self._stopping:
                    return
                job = self._jobs[episode_id]
                job.status, job.progress, job.error = "analyzing", 0.0, None
                self._active = episode_id
                self._save()
            try:
                self._process(episode_id)
            except Exception:
                log.exception("job %s broke", episode_id)
            finally:
                with self._cond:
                    self._active = None
                    self._cond.notify_all()

    def _request(self, episode: LibraryEpisode) -> AnalysisRequest:
        video, subtitle = episode.video_path, episode.subtitle_path
        for path in (video, subtitle):
            if path and readable(str(path)) != str(path):
                message = f"The file name {readable(str(path))} is not valid UTF-8; rename the file"
                raise AnalysisFailed("no_video", message)
        if video is not None and not video.is_file():
            raise AnalysisFailed(
                "no_video",
                f"The video is not at {video} (the library calls it {episode.source_path}). "
                "Check MEDIA_DIR (or SPANGLISHER_PATH_MAP) and the volume mounts.",
            )
        return AnalysisRequest(
            episode=episode.info(),
            video_path=str(video) if video else None,
            subtitle_path=str(subtitle) if subtitle else None,
            lexicon_path=str(self.config.lexicon_path),
            work_dir=str(self.config.work_dir),
            provider=provider_choice(self.config),
            glossary_path=str(self._glossary_path(episode.series)) if episode.series else None,
            cache_dir=str(self.config.work_dir / "cache" / episode.id),
            output_path=str(self.config.work_dir / "jobs" / f"{episode.id}.bundle.json"),
        )

    def _glossary_path(self, series: str) -> Path:
        key = series.casefold()
        slug = re.sub(r"[^a-z0-9]+", "-", key).strip("-")[:40]
        return self.config.glossary_dir / f"{slug}-{hashlib.sha1(key.encode()).hexdigest()[:8]}.json"

    def _update_glossary(self, episode: LibraryEpisode, bundle: Bundle) -> None:
        if not episode.series:
            return
        path = self._glossary_path(episode.series)
        try:
            glossary = module("pipeline").evolve_glossary(bundle, load_glossary(path))
            write_atomic(path, json.dumps(glossary, ensure_ascii=False, indent=1), mkdir=True)
        except Exception:
            log.exception("the glossary of %s was not updated", episode.series)

    def _progress(self, episode_id: str, done: int, total: int) -> None:
        with self._cond:
            job = self._jobs[episode_id]
            job.progress = round(0.95 * done / total, 3) if total else 0.0

    def _process(self, episode_id: str) -> None:
        try:
            episode = self.library.episode(episode_id)
            if episode is None:
                raise AnalysisFailed("gone", "This episode is no longer in the library")
            request = self._request(episode)
            bundle = self.runner(request, lambda done, total: self._progress(episode_id, done, total))
            self.bundles.save(episode_id, bundle)
            self._update_glossary(episode, bundle)
            warnings = self.publisher.publish(episode, bundle)
        except Exception as error:  # noqa: BLE001 - becomes the job's error
            self._failed(episode_id, error)
            return
        analysis = bundle.analysis
        if analysis.windows_total and not analysis.windows_failed:  # else a later run reuses what it has
            shutil.rmtree(request.cache_dir, ignore_errors=True)
        with self._cond:
            job = self._jobs[episode_id]
            job.status, job.progress, job.error = "ready", 1.0, None
            job.attempts = job.outages = job.stalls = job.completed = job.interrupted = 0
            job.translated = any(cue.en for cue in bundle.cues)
            job.warnings = warnings
            self._save()

    def _failed(self, episode_id: str, error: Exception) -> None:
        with self._cond:
            job = self._jobs[episode_id]
            if self._stopping:
                job.status = "queued"  # picked up again at the next start
                self._save()
                return
            failure = describe_failure(error)
            message = failure.message
            if failure.kind == "rate_limited":
                if not failure.dated:  # waiting for a known reset date is not another blind try
                    job.attempts += 1
                if job.attempts <= self.max_attempts:
                    base, cap = self.retry_s
                    backoff = min(base * 2 ** min(max(job.attempts, 1) - 1, 20), cap)
                    delay = max(failure.retry_after or backoff, base)
                    longest = MAX_DATED_S if failure.dated else MAX_RETRY_S
                    self._wait(job, min(delay, longest), "The usage limit is reached.")
                    return
            elif failure.kind == "unavailable":
                job.outages += 1
                if failure.completed > job.completed:
                    job.completed, job.stalls = failure.completed, 0
                else:
                    job.stalls += 1
                if job.stalls < self.max_stalls:
                    base, cap = self.outage_retry_s
                    delay = min(base * 2 ** min(job.outages - 1, 20), cap)
                    self._wait(job, delay, "The LLM is not answering.")
                    return
                done = f" {job.completed} of {failure.total} parts are done and kept." if job.completed else ""
                message = (
                    f"Gave up after {job.stalls} tries without progress: {failure.message}.{done} "
                    "Analyze again to retry."
                )
            elif failure.kind == "not_logged_in":
                message = f"{message} {LOGIN_INSTRUCTION}"
            elif failure.kind == "error":
                log.error("analysis of %s failed", episode_id, exc_info=error)
            job.status, job.error = "error", readable(message)
            self._save()

    def _wait(self, job: Job, delay: float, reason: str) -> None:
        """Queue the job again in `delay` seconds; nothing else starts before then."""
        job.status, job.not_before = "queued", time.time() + delay
        self._paused_until = job.not_before
        now = datetime.now().astimezone()
        at = now + timedelta(seconds=delay)
        when = f"{at:%H:%M %Z}" if at.date() == now.date() else f"{at:%a %d %b, %H:%M %Z}"
        job.error = f"{reason} Trying again at {when}."
        self._save()


class Debouncer:
    """Run `action` once, a little after the last of a burst of requests."""

    def __init__(self, action: Callable[[], None], delay_s: float = 3.0, max_wait_s: float = 30.0):
        self.action = action
        self.delay_s = delay_s
        self.max_wait_s = max_wait_s
        self._lock = threading.Lock()
        self._running = threading.Lock()
        self._timer: threading.Timer | None = None
        self._first: float | None = None  # when the pending run was first asked for
        self._closed = False

    def request(self) -> None:
        with self._lock:
            if self._closed:
                return
            now = time.monotonic()
            self._first = now if self._first is None else self._first
            if self._timer:
                self._timer.cancel()
            delay = min(self.delay_s, max(0.0, self._first + self.max_wait_s - now))
            self._timer = threading.Timer(delay, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def _fire(self) -> None:
        with self._running:
            with self._lock:
                if self._first is None:
                    return
                self._first = None
            try:
                self.action()
            except Exception:
                log.exception("background re-rendering failed")

    def flush(self) -> None:
        """Run a pending action now, and wait for one that is running."""
        with self._lock:
            if self._timer:
                self._timer.cancel()
        self._fire()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._first = None
            if self._timer:
                self._timer.cancel()
        if self._running.acquire(timeout=10):  # let a run in progress finish
            self._running.release()
