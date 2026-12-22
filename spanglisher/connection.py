"""The Jellyfin connection, made in the web app or by the JELLYFIN_* variables, and changed while serving.

A connection made in the web app is kept in the data folder and wins over the variables. The web app has no
password, so nothing here gives out the API key, and a saved key is only ever sent where it already was.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .jellyfin import (
    DEFAULT_URL,
    JellyfinAuthError,
    JellyfinClient,
    JellyfinError,
    JellyfinNotFound,
    JellyfinUnreachable,
    check_url,
    without_credentials,
)
from .jobs import write_atomic
from .library import FolderLibrary, JellyfinLibrary, Library
from .probe import Probe
from .sync import PlaybackMonitor

log = logging.getLogger(__name__)

APP_NAME = "Spanglisher"  # of the API key that pairing makes
QUICK_CONNECT_S = 10 * 60.0 + 10  # Jellyfin forgets a code after 10 minutes
_POLL_S = 2.0
_PAIRING_TIMEOUT_S = 5.0  # of each request while pairing
_WAIT_S = 1.0  # how long a status request waits for the checks
_OFF = ("Quick Connect is turned off on this Jellyfin server. Turn it on under Dashboard > General, or paste "
        "an API key instead (Dashboard > API Keys).")
_EXPIRED = "The code expired before it was approved. Start again."


@dataclass(frozen=True)
class Settings:
    url: str
    api_key: str = field(repr=False)
    user: str | None  # to follow; None means the first
    source: str  # "web" or "env"


def load_saved(path: Path) -> Settings | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        url, key, user = data["url"], data["api_key"], data.get("user")
        if not (isinstance(url, str) and isinstance(key, str) and isinstance(user, str | None)):
            raise TypeError("not a connection")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        log.warning("ignoring %s, which cannot be read (%s)", path, type(error).__name__)
        return None
    return Settings(url, key, user, "web")


def effective_settings(config: Config) -> Settings | None:
    """What the web app saved, else what the environment says, else None."""
    if saved := load_saved(config.jellyfin_path):
        return saved
    if config.jellyfin_configured:
        return Settings(config.jellyfin_url, config.jellyfin_api_key, config.jellyfin_user, "env")
    return None


def _same_server(url: str, other: str) -> bool:
    try:
        return check_url(url) == check_url(other)
    except JellyfinError:
        return url == other


class Connection:
    """One Jellyfin connection and what is built on it; without one, the media folder."""

    def __init__(self, config: Config, settings: Settings | None, *, client: JellyfinClient | None = None,
                 library: Library | None = None):
        self.settings = settings
        self.problem: str | None = None  # why the settings cannot be used
        if client is None and settings:
            try:
                client = JellyfinClient(settings.url, settings.api_key)
            except JellyfinError as error:
                log.warning("Jellyfin is not used: %s", error)
                self.problem = str(error)
        self.client = client
        self.user = settings.user if settings else config.jellyfin_user
        if library is None and client:
            library = JellyfinLibrary(client, path_map=config.path_map, media_roots=config.media_roots,
                                      media_dir=config.media_dir, user_name=self.user)
        self.library: Library = library or FolderLibrary(config.media_dir)
        self.monitor = None
        if client:
            self.monitor = PlaybackMonitor(
                lambda: client.sessions(timeout=3.0), client.send_playstate, preferred_user=self.user)
        self.users: list[str] = []
        self.followed: str | None = None
        self.probe = Probe(self._check, ttl_s=15.0, initial=(False, ""))
        self.media_probe = Probe(self._check_media, ttl_s=30.0, initial=(None, None))

    def close(self) -> None:
        if self.client:
            self.client.close()

    def _check(self) -> tuple[bool, str]:
        assert self.client
        try:
            users = self.client.users()
            self.followed = self.client.resolve_user(self.user, users).name
        except JellyfinAuthError:
            if self.settings and self.settings.source == "web":
                return False, "Jellyfin rejected the saved API key. Connect it again under Settings."
            raise
        self.users = [user.name for user in users]
        return True, ""

    def _check_media(self) -> tuple[bool | None, str | None]:
        try:
            self.library.episodes()  # cached by the library
        except JellyfinError as error:
            return None, str(error)
        return getattr(self.library, "media", (None, None))

    def status(self, config: Config) -> dict:
        url = self.settings.url if self.settings else config.jellyfin_url or DEFAULT_URL
        body = {
            "configured": self.client is not None, "connected": False, "checking": False,
            "reason": self.problem, "url": without_credentials(url), "user": None, "users": [],
            "source": self.settings.source if self.settings else None, "media": {"ok": None, "detail": None},
        }
        if self.client is None:
            return body
        pending = [self.probe.start(), self.media_probe.start()]
        deadline = time.monotonic() + _WAIT_S  # the checks run meanwhile, so one wait does for both
        for done in pending:
            if done is not None and not done.wait(max(0.0, deadline - time.monotonic())):
                body["checking"] = True
        connected, reason = self.probe.result
        ok, detail = self.media_probe.result if connected else (None, None)  # else `reason` says why
        body.update(connected=connected, reason=reason or None, user=self.followed or self.user,
                    users=list(self.users), media={"ok": ok, "detail": detail})
        return body


class _Pairing:
    """One Quick Connect code and the thread that waits for its approval."""

    def __init__(self, url: str):
        self.url = url
        self.cancelled = threading.Event()
        self.thread: threading.Thread | None = None
        self.state = "waiting"  # waiting, done or failed
        self.code: str | None = None
        self.error: str | None = None


class JellyfinSetup:
    """The connection in use, and the ways to change it."""

    def __init__(self, config: Config, *, client: JellyfinClient | None = None, library: Library | None = None,
                 on_change: Callable[[], None] = lambda: None):
        self.config = config
        self.on_change = on_change
        self.current = Connection(config, effective_settings(config), client=client, library=library)
        self._changes = threading.Lock()  # one change at a time: the file and the objects agree
        self._pairing_control = threading.Lock()  # start and cancel, one at a time
        self._pairing_lock = threading.Lock()  # the pairing's fields
        self._pairing: _Pairing | None = None
        self._closed = False

    def status(self) -> dict:
        with self._pairing_lock:
            pairing = self._pairing and {
                "state": self._pairing.state, "code": self._pairing.code, "error": self._pairing.error}
        return {**self.current.status(self.config), "pairing": pairing}

    def save(self, url: str | None, api_key: str | None, user: str | None, *, set_user: bool) -> None:
        """Connect with what was typed, after trying it. Raises JellyfinError with why not."""
        self.cancel_pairing()
        with self._changes:
            current = self.current.settings
            address = check_url(url) if url else (
                current.url if current else self.config.jellyfin_url or DEFAULT_URL)
            same = current is not None and _same_server(address, current.url)
            key = (api_key or "").strip()
            if not key:
                if current is None:
                    raise JellyfinError("Paste an API key, or pair with Quick Connect")
                if not same:
                    raise JellyfinError(
                        "A new address needs its own API key: paste one, or pair with Quick Connect")
                key, address = current.api_key, current.url  # the saved key goes where it went before
            name = (user or "").strip() or None if set_user else (current.user if same else None)
            self._connect(Settings(address, key, name, "web"))

    def forget(self) -> None:
        """Drop the connection made in the web app, and fall back to the variables."""
        self.cancel_pairing()
        with self._changes:
            self.config.jellyfin_path.unlink(missing_ok=True)
            self._use(Connection(self.config, effective_settings(self.config)))

    def _connect(self, settings: Settings) -> None:
        """Try the settings, then keep and use them. Raises JellyfinError. The caller holds `_changes`."""
        client = JellyfinClient(settings.url, settings.api_key)
        try:
            users = client.users()
            names = [user.name for user in users]
            if settings.user and settings.user.casefold() not in (name.casefold() for name in names):
                raise JellyfinError(f"Jellyfin has no user named {settings.user[:100]!r}")
            followed = client.resolve_user(settings.user, users).name
        except JellyfinAuthError:
            client.close()
            raise JellyfinError("Jellyfin rejected the API key") from None
        except JellyfinNotFound:
            client.close()
            raise JellyfinError(f"{client.url} does not answer like a Jellyfin server") from None
        except JellyfinError:
            client.close()
            raise
        connection = Connection(self.config, settings, client=client)
        connection.users, connection.followed = names, followed
        connection.probe.put((True, ""))
        data = {"url": settings.url, "api_key": settings.api_key, "user": settings.user}
        write_atomic(self.config.jellyfin_path, json.dumps(data), mkdir=True, mode=0o600)
        self._use(connection)

    def _use(self, connection: Connection) -> None:
        old, self.current = self.current, connection
        old.close()  # once the requests that use it have ended
        self.on_change()

    # Quick Connect

    def pair(self, url: str) -> None:
        """Ask the server at `url` for a code. Raises JellyfinError only for an unusable address; what goes
        wrong after that is in the status."""
        url = check_url(url)
        with self._pairing_control:
            old = self._pairing
            if self._closed or (old and old.state == "waiting" and old.url == url):
                return
            self._end_pairing()
            pairing = _Pairing(url)
            client = JellyfinClient(url, None, device_id=f"spanglisher-pairing-{secrets.token_hex(8)}",
                                    timeout=_PAIRING_TIMEOUT_S)
            error = secret = None
            try:
                if not client.quick_connect_enabled():
                    error = _OFF
                else:
                    pairing.code, secret = client.quick_connect_start()
            except JellyfinAuthError:  # turned off in the meantime
                error = _OFF
            except JellyfinNotFound:
                error = f"{client.url} does not answer like a Jellyfin server"
            except JellyfinError as failure:
                error = str(failure)
            if error:
                pairing.state, pairing.error = "failed", error
                client.close()
            else:
                pairing.thread = threading.Thread(
                    target=self._wait_for_approval, args=(pairing, client, secret),
                    name="spanglisher-jellyfin-pairing", daemon=True)
                pairing.thread.start()
            with self._pairing_lock:
                self._pairing = pairing

    def cancel_pairing(self) -> None:
        with self._pairing_control:
            self._end_pairing()

    def close(self) -> None:
        self._closed = True
        self.cancel_pairing()
        self.current.close()

    def _end_pairing(self) -> None:
        with self._pairing_lock:
            pairing, self._pairing = self._pairing, None
        if pairing:
            pairing.cancelled.set()
            if pairing.thread:
                pairing.thread.join(4 * _PAIRING_TIMEOUT_S)

    def _wait_for_approval(self, pairing: _Pairing, client: JellyfinClient, secret: str) -> None:
        try:
            error = self._follow(pairing, client, secret)
        except JellyfinError as failure:
            error = str(failure)
        except Exception:  # shown in the web app
            log.exception("pairing with Jellyfin broke")
            error = "Pairing broke; see the server log."
        finally:
            client.close()
        if error:
            log.warning("pairing with Jellyfin failed: %s", error)
        with self._pairing_lock:
            pairing.state, pairing.error = ("failed", error) if error else ("done", None)
            pairing.code = None

    def _follow(self, pairing: _Pairing, client: JellyfinClient, secret: str) -> str | None:
        """Wait for the approval; returns what went wrong."""
        deadline = time.monotonic() + QUICK_CONNECT_S
        misses = 0
        while not pairing.cancelled.wait(_POLL_S):
            try:
                approved = client.quick_connect_approved(secret)
                misses = 0
            except JellyfinAuthError:
                return _OFF
            except JellyfinNotFound:
                return _EXPIRED
            except JellyfinUnreachable as error:
                misses += 1
                if misses >= 5:
                    return str(error)
                continue
            if approved:
                return self._finish(pairing, client, secret)
            if time.monotonic() > deadline:
                return _EXPIRED
        return None  # cancelled

    def _finish(self, pairing: _Pairing, client: JellyfinClient, secret: str) -> str | None:
        """Turn the approval into an API key of our own, and end the session it gave."""
        token, name, admin = client.quick_connect_sign_in(secret)
        session = JellyfinClient(pairing.url, token, timeout=_PAIRING_TIMEOUT_S)
        try:
            if not admin:
                return (f"{name or 'That user'} is not a Jellyfin administrator, which Spanglisher needs. Approve "
                        "the code while signed in as an administrator, or paste an API key.")
            if pairing.cancelled.is_set():
                return None
            try:
                key = session.create_api_key(APP_NAME)
            except JellyfinAuthError:
                return "Jellyfin refused to make an API key for Spanglisher. Paste one instead (Dashboard > API Keys)."
            used = False
            try:
                with self._changes:
                    if not pairing.cancelled.is_set():
                        self._connect(Settings(pairing.url, key, name or None, "web"))
                        used = True
            finally:
                if not used:  # cancelled, or it did not work: leave no key behind
                    with suppress(JellyfinError):
                        session.revoke_api_key(key)
            return None
        finally:
            try:
                session.sign_out()
            except JellyfinError as error:
                log.warning("the pairing session was not ended: %s", error)
            session.close()
