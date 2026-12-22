"""The HTTP API and the web client. See docs/ARCHITECTURE.md for the contract.

There is no login: this is for a home network. State-changing requests from other sites are refused.
"""

from __future__ import annotations

import importlib
import importlib.abc
import ipaddress
import itertools
import logging
import re
import sys
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .config import Config
from .connection import JellyfinSetup
from .jellyfin import JellyfinClient, JellyfinError
from .jobs import (
    BundleStore,
    Debouncer,
    Jobs,
    LexiconBuilder,
    Publisher,
    Runner,
    module,
    provider_choice,
    save_choice,
    stored_choice,
)
from .lexicon import LexiconMissing
from .library import Library, LibraryEpisode
from .llm import CLAUDE_LOGIN_COMMAND, ClaudeProvider, CodexLogin, CodexProvider, LLMError
from .models import Bundle, Help, Level, Unit
from .probe import Probe
from .sync import PlaybackMonitor, PlaybackUnavailable

log = logging.getLogger(__name__)

_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_HOST_HEADER = re.compile(r"(?:\[(?P<ipv6>[^\]]*)\]|(?P<name>[^\[\]:]*))(?::\d*)?")
_LOCAL_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal")  # not to be had on the internet
_MAX_SENSES = 8
_LLM_WAIT_S = 1.0  # how long GET /api/llm waits for the login checks
_BUILDING = "The dictionary is being built. This takes a few minutes."

_NO_WEB_CLIENT = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Spanglisher</title>
<body style="font-family: sans-serif; max-width: 34em; margin: 2em auto; padding: 0 1em">
<h1>Spanglisher is running</h1>
<p>The web client has not been built. Run <code>npm ci &amp;&amp; npm run build</code> in <code>web/</code>,
or use the Docker image, which builds it.</p>
<p>The API is at <a href="/api/health">/api/health</a>.</p>"""

_PERSONS = {
    (1, "Sing"): "1st person singular (yo)",
    (2, "Sing"): "2nd person singular (tú)",
    (3, "Sing"): "3rd person singular (él, ella, usted)",
    (1, "Plur"): "1st person plural (nosotros)",
    (2, "Plur"): "2nd person plural (vosotros)",
    (3, "Plur"): "3rd person plural (ellos, ustedes)",
}
_TENSES = {
    ("Ind", "Pres"): "present",
    ("Ind", "Past"): "preterite",
    ("Ind", "Imp"): "imperfect",
    ("Ind", "Fut"): "future",
    ("Sub", "Pres"): "present subjunctive",
    ("Sub", "Imp"): "imperfect subjunctive",
    ("Sub", "Past"): "imperfect subjunctive",
    ("Sub", "Fut"): "future subjunctive",
}
_NONFINITE = {"Inf": "infinitive", "Ger": "gerund", "Part": "past participle"}


def describe_verb(unit: Unit) -> str:
    """The verb form in words, such as "preterite, 1st person plural (nosotros)"."""
    morph = unit.morph
    if unit.pos not in ("VERB", "AUX"):
        return ""
    if morph.verb_form in _NONFINITE:
        return _NONFINITE[morph.verb_form]
    if morph.mood == "Cnd":
        tense = "conditional"
    elif morph.mood == "Imp":
        tense = "imperative"
    else:
        tense = _TENSES.get((morph.mood, morph.tense), "")
    return ", ".join(part for part in (tense, _PERSONS.get((morph.person, morph.number), "")) if part)


class _HideSpacy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "spacy":
            raise ImportError("spaCy stays out of the server process")


def preload_lemminflect() -> None:
    """Quizzes need lemminflect, which imports spaCy when it can, only to add an extension we do not use."""
    if "lemminflect" in sys.modules or "spacy" in sys.modules:
        return
    blocker = _HideSpacy()
    sys.meta_path.insert(0, blocker)
    try:
        importlib.import_module("lemminflect")
    finally:
        sys.meta_path.remove(blocker)


def _is_ip(text: str, version: int) -> bool:
    try:
        return ipaddress.ip_address(text).version == version
    except ValueError:
        return False


def host_allowed(header: str, listed: tuple[str, ...]) -> bool:
    """Whether a Host header names this server in a way that only the home network can.

    A web site can point its own domain at a private address (DNS rebinding). The requests of its
    pages then pass the Origin check, and only the domain in Host gives them away.
    """
    match = _HOST_HEADER.fullmatch(header.lower())
    if not match:
        return False
    if match["ipv6"] is not None:
        return _is_ip(match["ipv6"], 6)
    name = match["name"].removesuffix(".")
    if name in listed or name.endswith(_LOCAL_SUFFIXES) or _is_ip(name, 4):
        return True
    return re.fullmatch(r"[a-z0-9_-]+", name) is not None  # a single label, such as localhost


class SettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: Level | None = None
    help: Help | None = None
    offset_ms: int | None = Field(None, ge=-600_000, le=600_000)
    english_mode: Literal["always", "tap", "hidden"] | None = None
    onboarded: bool | None = None


class Ingest(BaseModel):
    force: bool = False


class JellyfinChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str | None = Field(None, max_length=300)
    api_key: str | None = Field(None, max_length=200)
    user: str | None = Field(None, max_length=100)


class JellyfinPair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(max_length=300)


class LlmChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    choice: Literal["auto", "codex", "claude", "dictionary"]


class Command(BaseModel):
    command: Literal["play", "pause", "seek"]
    position_ms: int | None = Field(None, ge=0)


class Tap(BaseModel):
    episode_id: str
    unit_id: str
    action: Literal["knew", "didnt_know", "review", "stop", "reset"]


class Answer(BaseModel):
    item_id: str | int
    choice: int | None = None


class Answers(BaseModel):
    answers: list[Answer]


class _Forward:
    """What `current()` returns at each use: the lexicon once it is built, or the library of the connection
    in use."""

    def __init__(self, current: Callable[[], object]):
        self._current = current

    def __getattr__(self, name: str):
        return getattr(self._current(), name)


class Services:
    """Everything the endpoints use, built on first use. Pass any of them in to replace it."""

    def __init__(
        self,
        config: Config,
        *,
        library: Library | None = None,
        lexicon=None,
        learner=None,
        jellyfin: JellyfinClient | None = None,
        runner: Runner | None = None,
        codex=None,
        claude=None,
        web_dir: Path | None = None,
        lexicon_builder: LexiconBuilder | None = None,
        rerender_delay_s: float = 3.0,
        retry_s: tuple[float, float] = (60.0, 1800.0),
        outage_retry_s: tuple[float, float] = (120.0, 1800.0),
    ):
        self.config = config
        self.web_dir = Path(web_dir) if web_dir else Path(__file__).parent / "web" / "dist"
        self._lock = threading.RLock()
        self._lexicon = lexicon
        self.lexicon_builder = lexicon_builder
        self._learner = learner
        self.codex = codex or CodexProvider()
        self.claude = claude or ClaudeProvider()
        self.setup = JellyfinSetup(
            config, client=jellyfin, library=library, on_change=self._connection_changed)
        current_library = _Forward(lambda: self.library)  # what the jobs and the publisher hold
        self.bundles = BundleStore(config.bundles_dir)
        self.publisher = Publisher(current_library, config.out_dir, self.render)
        self.jobs = Jobs(
            config, current_library, self.bundles, self.publisher, runner,
            retry_s=retry_s, outage_retry_s=outage_retry_s,
        )
        self.rerender = Debouncer(self.rerender_all, rerender_delay_s)
        self.codex_probe = Probe(self._check_codex, ttl_s=60.0)
        # Claude is signed in from a terminal, which this process does not hear about.
        self.claude_probe = Probe(self._check_claude, ttl_s=10.0)
        self.codex_login = CodexLogin(self.codex, self.codex_probe.put)
        self._revisions = itertools.count(1)
        self.revision = 0  # changes whenever the learner model does
        self._exposed: set[str] = set()
        self._translated: dict[str, tuple[int, bool]] = {}
        self.views: dict[str, tuple[tuple, dict]] = {}

    def start(self) -> None:
        if self.lexicon_builder:
            self.lexicon_builder.start()
        self.jobs.start()

    def close(self) -> None:
        self.codex_login.close()
        if self.lexicon_builder:
            self.lexicon_builder.stop()
        self.jobs.stop()
        self.rerender.close()
        self.setup.close()
        if self._learner is not None and hasattr(self._learner, "close"):
            self._learner.close()

    # the Jellyfin connection, which the web app can change

    @property
    def library(self) -> Library:
        return self.setup.current.library

    @property
    def jellyfin(self) -> JellyfinClient | None:
        return self.setup.current.client

    @property
    def monitor(self) -> PlaybackMonitor | None:
        return self.setup.current.monitor

    def _connection_changed(self) -> None:
        self.views.clear()
        self._translated.clear()

    @property
    def lexicon(self):
        """Raises LexiconMissing, which the API answers with 503."""
        with self._lock:
            if self._lexicon is None:
                status, error = self.lexicon_state()
                if status == "building":
                    raise LexiconMissing(_BUILDING)
                if status == "failed":
                    raise LexiconMissing(f"The dictionary could not be built, and is tried again later: {error}")
                self._lexicon = module("lexicon").Lexicon(self.config.lexicon_path)
            return self._lexicon

    def lexicon_state(self) -> tuple[str, str | None]:
        """("ready", "building", "failed" or "missing", why building it failed)."""
        if self._lexicon is not None:
            return "ready", None
        if self.lexicon_builder:
            return self.lexicon_builder.state()
        return ("ready" if self.config.lexicon_path.is_file() else "missing"), None

    @property
    def learner(self):
        with self._lock:
            if self._learner is None:
                lexicon = _Forward(lambda: self.lexicon)
                self._learner = module("learner").Learner(self.config.learner_path, lexicon)
            return self._learner

    def learner_changed(self) -> None:
        self.revision = next(self._revisions)

    def render(self, bundle: Bundle) -> str:
        choices = module("decide").choose_glosses(bundle, self.learner)
        return module("render").render_srt(bundle, choices)

    # episodes

    def episode(self, episode_id: str) -> LibraryEpisode:
        """An episode the library knows; ids never reach the file system any other way."""
        found = self.library.episode(episode_id) if _SAFE_ID.fullmatch(episode_id) else None
        if found is None:
            raise HTTPException(404, "Unknown episode")
        return found

    def bundle(self, episode_id: str) -> Bundle:
        self.episode(episode_id)
        bundle = self.bundles.load(episode_id)
        if bundle is None:
            raise HTTPException(404, "This episode has not been analyzed yet")
        return bundle

    def unit(self, episode_id: str, unit_id: str) -> Unit:
        found = next((u for u in self.bundle(episode_id).units if u.id == unit_id), None)
        if found is None:
            raise HTTPException(404, "Unknown word")
        return found

    def _is_translated(self, episode_id: str) -> bool:
        mtime = self.bundles.mtime_ns(episode_id)
        if mtime is None:
            return False
        cached = self._translated.get(episode_id)
        if cached is None or cached[0] != mtime:
            bundle = self.bundles.load(episode_id)
            cached = (mtime, bool(bundle and any(cue.en for cue in bundle.cues)))
            self._translated[episode_id] = cached
        return cached[1]

    def entry(self, episode: LibraryEpisode) -> dict:
        job = self.jobs.state(episode.id)
        translated = job.translated if job.translated is not None else self._is_translated(episode.id)
        return {
            **episode.info().model_dump(),
            "status": job.status,
            "error": job.error if job.status in ("queued", "error") else None,
            "progress": job.progress if job.status == "analyzing" else None,
            "watched": episode.played,
            "translated": translated,
            # a finished analysis stays usable while a new one waits or after it failed
            "viewable": self.bundles.mtime_ns(episode.id) is not None,
        }

    # the learner

    def record_watched(self, episodes: list[LibraryEpisode]) -> None:
        """Give the learner the words of episodes marked as played."""
        if self.lexicon_state()[0] != "ready":
            return  # next time
        for episode in episodes:
            if not episode.played or episode.id in self._exposed:
                continue
            bundle = self.bundles.load(episode.id)
            if bundle is None:
                continue
            try:
                self.learner.record_exposures(episode.id, bundle.units)
            except Exception:  # the episode list must still load
                log.exception("could not record exposures for %s", episode.id)
                return
            self._exposed.add(episode.id)
            self.learner_changed()

    def rerender_all(self) -> None:
        """Rewrite the glossed files of unwatched episodes that have a bundle, whatever became of
        a later analysis. Not one being played, nor one being analyzed."""
        monitor, library = self.monitor, self.library
        playing = monitor.playing_item_ids() if monitor else set()
        for episode in library.episodes():
            if episode.played or episode.id in playing or self.jobs.state(episode.id).status == "analyzing":
                continue
            bundle = self.bundles.load(episode.id)
            if bundle is None:
                continue
            try:
                self.jobs.set_warnings(episode.id, self.publisher.publish(episode, bundle))
            except Exception:
                log.exception("could not re-render %s", episode.id)

    # health

    def _check_codex(self) -> tuple[bool, str]:
        return self.codex.check()

    def _check_claude(self) -> tuple[bool, str]:
        return self.claude.check()

    def health(self) -> dict:
        status, error = self.lexicon_state()
        lexicon = status == "ready"
        if provider_choice(self.config) == "dictionary":
            codex, codex_reason = False, ("Dictionary mode is chosen in Settings" if stored_choice(self.config)
                                          else "SPANGLISHER_PROVIDER is set to dictionary")
        else:
            codex, codex_reason = self.codex_probe()
        connection = self.setup.current
        if connection.client:
            connected, reason = connection.probe()
        else:
            connected, reason = False, connection.problem or "Jellyfin is not connected (see Settings)"
        return {
            "ok": lexicon,
            "lexicon": lexicon,
            "lexicon_status": status,
            "lexicon_error": error,
            "codex": {"available": codex, "reason": codex_reason or None},
            "jellyfin": {
                "configured": connection.client is not None,
                "connected": connected,
                "reason": reason or None,
            },
        }

    # the LLM

    def llm(self) -> dict:
        """Which engines can translate, and which one the next analysis will use."""
        choice = provider_choice(self.config)
        login = self.codex_login.status()  # before the checks: a finished sign-in then shows as signed in
        engines = {"codex": (self.codex, self.codex_probe), "claude": (self.claude, self.claude_probe)}
        pending = {name: probe.start() for name, (_, probe) in engines.items()}
        deadline = time.monotonic() + _LLM_WAIT_S  # the checks run meanwhile, so one wait does for both
        found = {}
        for name, (provider, probe) in engines.items():
            done = pending[name]
            checking = done is not None and not done.wait(max(0.0, deadline - time.monotonic()))
            logged_in, reason = probe.result
            found[name] = {"installed": provider.installed(), "logged_in": logged_in, "checking": checking,
                           "reason": reason or None}
        codex = found["codex"]
        if login and login["state"] == "done" and not (codex["logged_in"] or codex["checking"]):
            login = None  # signed out since
        usable = [name for name, engine in found.items() if engine["logged_in"] and choice in ("auto", name)]
        return {
            "choice": choice,
            "active": usable[0] if usable else None,
            "codex": {**codex, "login": login},
            "claude": {**found["claude"], "command": CLAUDE_LOGIN_COMMAND},
        }

    def codex_sign_out(self) -> None:
        if self.jobs.busy():
            raise HTTPException(409, "An analysis is running. Sign out when it has finished.")
        self.codex_login.cancel()  # a sign-in under way would sign in again
        try:
            self.codex.logout()
        except LLMError as error:
            raise HTTPException(502, str(error)) from error
        finally:
            self.codex_probe.put(self._check_codex())

    def playback(self) -> dict:
        body = {
            "connected": False, "episode_id": None, "title": None, "session_id": None, "device": None,
            "can_control": False, "paused": False, "position_ms": None, "reason": None,
        }
        monitor = self.monitor
        if monitor is None:
            body["reason"] = "No playback connection (Jellyfin is not configured)"
        else:
            status = monitor.status()
            session, position = status.session, status.position
            episode = None
            if session:
                episode = self.library.peek(session.item_id or "")
                body.update(
                    session_id=session.id,
                    device=session.device_name or session.client,
                    can_control=session.supports_remote_control,
                    episode_id=episode.id if episode else None,
                    title=episode.title if episode else session.item_name,
                )
            body["reason"] = status.error
            if position:
                body.update(connected=True, paused=position.paused, position_ms=position.position_ms)
                if position.stalled:
                    body["reason"] = "The player has stopped reporting its position"
                elif not episode:
                    body["reason"] = "What is playing is not in the library"
        body["server_time_ms"] = int(time.time() * 1000)  # when position_ms was true
        return body

    # the phone view

    def view(self, episode_id: str) -> dict:
        episode = self.episode(episode_id)
        key = (self.bundles.mtime_ns(episode_id), self.revision)
        cached = self.views.get(episode_id)
        if cached is None or cached[0] != key:
            cached = (key, self._build_view(episode_id))
            if len(self.views) >= 8:
                self.views.clear()
            self.views[episode_id] = cached
        warnings = self.jobs.state(episode_id).warnings
        analysis = cached[1]["analysis"]
        return {
            "episode": self.entry(episode),
            **cached[1],
            "analysis": {**analysis, "warnings": [*analysis["warnings"], *warnings]},
        }

    def _build_view(self, episode_id: str) -> dict:
        bundle = self.bundle(episode_id)
        learner = self.learner
        decide = module("decide")
        choices = decide.choose_glosses(bundle, learner)
        units: dict[int, list[dict]] = {}
        for unit in sorted(bundle.units, key=lambda u: u.token_start):
            choice = choices.get(unit.id)
            units.setdefault(unit.cue_id, []).append(
                {
                    **unit.model_dump(),
                    "glossed": choice is not None,
                    "shown_gloss": choice.gloss if choice else "",
                    "infinitive": choice.infinitive if choice else "",
                    "p_known": learner.p_known(unit),
                }
            )
        return {
            "analysis": bundle.analysis.model_dump(),
            "forecast": decide.forecast(bundle, choices),
            "cues": [{**cue.model_dump(), "units": units.get(cue.id, [])} for cue in bundle.cues],
        }

    def word(self, episode_id: str, unit_id: str) -> dict:
        unit = self.unit(episode_id, unit_id)
        lexicon, learner = self.lexicon, self.learner
        senses = lexicon.senses(unit.lemma, unit.pos) or lexicon.senses(unit.lemma)
        senses = [{"gloss": s.gloss, "tags": list(s.tags)} for s in senses[:_MAX_SENSES]]
        if not senses and unit.kind == "phrase" and (gloss := lexicon.phrases().get(unit.dictionary_form)):
            senses = [{"gloss": gloss, "tags": []}]
        return {
            "surface": unit.surface,
            "lemma": unit.lemma,
            "pos": unit.pos,
            "dictionary_form": unit.dictionary_form,
            "verb_form": describe_verb(unit),
            "gloss": unit.gloss,
            "senses": senses,
            "p_known": learner.p_known(unit),
            "status": learner.status(learner.key_of(unit)),
        }


def create_app(config: Config | None = None, **overrides) -> FastAPI:
    """`overrides` are the keyword arguments of Services."""
    preload_lemminflect()
    services = Services(config or Config.from_env(), **overrides)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services.start()
        try:
            yield
        finally:
            services.close()

    app = FastAPI(title="Spanglisher", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.services = services

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        host = request.headers.get("host", "")
        if not host_allowed(host, services.config.hosts):
            detail = (
                f"The host name {host[:100]!r} is refused, so that web sites cannot reach this server "
                "through their own domain. Open it by IP address or a local name (such as server.local), "
                "or add the name to SPANGLISHER_HOSTS."
            )
            return JSONResponse({"detail": detail}, status_code=403)
        changes_state = request.method not in _SAFE_METHODS
        if changes_state and origin is not None and urlsplit(origin).netloc.lower() != host.lower():
            return JSONResponse({"detail": "Requests from other sites are refused"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError):
        detail = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'][1:]) or e['loc'][0]}: {e['msg']}" for e in error.errors()
        )
        return JSONResponse({"detail": detail}, status_code=422)

    @app.exception_handler(LexiconMissing)
    async def no_lexicon(request: Request, error: LexiconMissing):
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.exception_handler(JellyfinError)
    async def jellyfin_failed(request: Request, error: JellyfinError):
        return JSONResponse({"detail": str(error)}, status_code=502)

    @app.exception_handler(Exception)
    async def failed(request: Request, error: Exception):
        return JSONResponse({"detail": "Internal error; see the server log"}, status_code=500)

    @app.get("/api/health")
    def health():
        return services.health()

    @app.get("/api/llm")
    def llm_status():
        return services.llm()

    @app.put("/api/llm")
    def choose_llm(body: LlmChoice):
        save_choice(services.config, body.choice)
        return services.llm()

    @app.post("/api/llm/codex/login", status_code=202)
    def codex_login():
        services.codex_login.start()
        return services.llm()

    @app.delete("/api/llm/codex/login")
    def codex_cancel():
        services.codex_login.cancel()
        return services.llm()

    @app.post("/api/llm/codex/logout")
    def codex_logout():
        services.codex_sign_out()
        return services.llm()

    @app.get("/api/jellyfin")
    def jellyfin_status():
        return services.setup.status()

    @app.put("/api/jellyfin")
    def connect_jellyfin(body: JellyfinChange):
        given = body.model_fields_set
        if not given:
            raise HTTPException(422, "Give a url, an api_key or a user")
        try:
            services.setup.save(body.url, body.api_key, body.user, set_user="user" in given)
        except JellyfinError as error:
            raise HTTPException(422, str(error)) from error
        return services.setup.status()

    @app.delete("/api/jellyfin")
    def forget_jellyfin():
        services.setup.forget()
        return services.setup.status()

    @app.post("/api/jellyfin/pair", status_code=202)
    def pair_jellyfin(body: JellyfinPair):
        try:
            services.setup.pair(body.url)
        except JellyfinError as error:
            raise HTTPException(422, str(error)) from error
        return services.setup.status()

    @app.delete("/api/jellyfin/pair")
    def cancel_pairing():
        services.setup.cancel_pairing()
        return services.setup.status()

    @app.get("/api/settings")
    def settings():
        return services.learner.settings

    @app.put("/api/settings")
    def change_settings(patch: SettingsPatch):
        changes = patch.model_dump(exclude_unset=True, exclude_none=True)
        before = services.learner.settings
        after = services.learner.update_settings(**changes) if changes else before
        if changes:
            services.learner_changed()
        if (after.level, after.help) != (before.level, before.help):
            services.rerender.request()
        return after

    @app.get("/api/episodes")
    def episodes():
        found = services.library.episodes()
        services.record_watched(found)
        return [services.entry(episode) for episode in found]

    @app.post("/api/episodes/{episode_id}/ingest", status_code=202)
    def ingest(episode_id: str, body: Ingest | None = None):
        episode = services.episode(episode_id)
        _ = services.lexicon  # the analysis needs it: a 503 now is better than a failed job later
        return {"status": services.jobs.submit(episode.id, force=bool(body and body.force))}

    @app.get("/api/episodes/{episode_id}/view")
    def view(episode_id: str):
        return services.view(episode_id)

    @app.get("/api/playback")
    def playback():
        return services.playback()

    @app.post("/api/playback/command", status_code=204)
    def command(body: Command):
        monitor = services.monitor
        if monitor is None:
            raise HTTPException(409, "No playback connection (Jellyfin is not configured)")
        try:
            monitor.command(body.command, body.position_ms)
        except PlaybackUnavailable as error:
            raise HTTPException(409, str(error)) from error
        return Response(status_code=204)

    @app.get("/api/word")
    def word(episode_id: str, unit_id: str):
        return services.word(episode_id, unit_id)

    @app.post("/api/taps", status_code=204)
    def tap(body: Tap):
        unit = services.unit(body.episode_id, body.unit_id)
        services.learner.record_tap(body.episode_id, unit, body.action)
        services.learner_changed()
        if body.action in ("stop", "didnt_know"):
            services.rerender.request()
        return Response(status_code=204)

    @app.get("/api/quiz/{episode_id}")
    def quiz(episode_id: str, kind: Literal["post", "warmup"] = "post"):
        bundle = services.bundle(episode_id)
        built = module("quiz").build_quiz(bundle, services.learner, services.lexicon, kind)
        if kind == "post":  # after building, so the credit does not change what counts as glossed
            services.learner.record_exposures(episode_id, bundle.units)
            services.learner_changed()
        return built

    @app.get("/api/placement")
    def placement():
        return module("quiz").build_placement(services.learner, services.lexicon)

    @app.post("/api/quiz/{quiz_id}/answers")
    def answers(quiz_id: str, body: Answers):
        quiz_module = module("quiz")
        try:
            result = quiz_module.grade_quiz(
                quiz_id, [a.model_dump() for a in body.answers], services.learner
            )
        except quiz_module.QuizNotFound as error:
            raise HTTPException(404, "Unknown quiz") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        services.learner_changed()
        services.rerender.request()
        return result

    @app.get("/api/export")
    def export():
        return services.learner.export()

    @app.get("/{path:path}")
    def web(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "No such endpoint")
        root = services.web_dir.resolve()
        index = root / "index.html"
        if not index.is_file():
            return HTMLResponse(_NO_WEB_CLIENT, headers={"Cache-Control": "no-cache"})
        try:
            target = (root / path).resolve()
            found = target.is_relative_to(root) and target.is_file()
        except (OSError, ValueError):
            found = False
        if not found:
            if "." in path.rsplit("/", 1)[-1]:
                raise HTTPException(404, "Not found")
            target = index
        # The client's file names do not change between versions, so always revalidate.
        return FileResponse(target, headers={"Cache-Control": "no-cache"})

    return app
