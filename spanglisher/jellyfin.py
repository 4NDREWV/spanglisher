"""The few Jellyfin 12 endpoints the service uses.

Authentication is the `Authorization: MediaBrowser ...` header only (X-Emby-Token is gone in 12.0).
The API key, tokens and the Quick Connect secret are never logged and never part of an error message.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

logging.getLogger("httpx").setLevel(logging.WARNING)  # it logs whole URLs, one of which has a secret

CLIENT_VERSION = "0.1.0"
DEFAULT_URL = "http://localhost:8096"
BAD_URL = f"The address must be an http or https URL without a user name or password, such as {DEFAULT_URL}"
TICKS_PER_MS = 10_000
COMMANDS = {"play": "Unpause", "pause": "Pause", "seek": "Seek"}


class JellyfinError(Exception):
    """Any failure talking to Jellyfin; the message is safe to show."""


class JellyfinUnreachable(JellyfinError):
    """No answer: the server is down, the address is wrong, or it timed out."""


class JellyfinAuthError(JellyfinError):
    """The API key was rejected."""


class JellyfinNotFound(JellyfinError):
    pass


@dataclass(frozen=True)
class User:
    id: str
    name: str


@dataclass(frozen=True)
class Session:
    id: str
    user_name: str | None = None
    client: str = ""
    device_name: str = ""
    item_id: str | None = None
    item_name: str | None = None
    media_type: str | None = None
    position_ticks: int | None = None
    is_paused: bool = False
    can_seek: bool = False
    last_playback_checkin: datetime | None = None
    last_activity: datetime | None = None
    supports_remote_control: bool = False
    supports_media_control: bool = False


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    type: str = "Episode"
    series: str | None = None
    season: int | None = None
    episode: int | None = None
    path: str | None = None
    played: bool = False


def normalize_id(value: str) -> str:
    """Jellyfin writes the same id with and without dashes; use one form everywhere."""
    return value.replace("-", "").lower()


def parse_time(value: object) -> datetime | None:
    """A Jellyfin timestamp, or None when missing or the .NET default year 1."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.year > 1 and parsed.tzinfo else None


def _session(data: dict) -> Session:
    item = data.get("NowPlayingItem") or {}
    state = data.get("PlayState") or {}
    ticks = state.get("PositionTicks")
    return Session(
        id=str(data.get("Id") or ""),
        user_name=data.get("UserName"),
        client=data.get("Client") or "",
        device_name=data.get("DeviceName") or "",
        item_id=normalize_id(item["Id"]) if item.get("Id") else None,
        item_name=item.get("Name"),
        media_type=item.get("MediaType"),
        position_ticks=ticks if isinstance(ticks, int) else None,
        is_paused=bool(state.get("IsPaused")),
        can_seek=bool(state.get("CanSeek")),
        last_playback_checkin=parse_time(data.get("LastPlaybackCheckIn")),
        last_activity=parse_time(data.get("LastActivityDate")),
        supports_remote_control=bool(data.get("SupportsRemoteControl")),
        supports_media_control=bool(data.get("SupportsMediaControl")),
    )


def _item(data: dict) -> Item:
    return Item(
        id=normalize_id(data["Id"]),
        name=data.get("Name") or "",
        type=data.get("Type") or "",
        series=data.get("SeriesName"),
        season=data.get("ParentIndexNumber"),
        episode=data.get("IndexNumber"),
        path=data.get("Path"),
        played=bool((data.get("UserData") or {}).get("Played")),
    )


def without_credentials(url: str) -> str:
    parts = urlsplit(url)
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def check_url(url: str) -> str:
    """An address typed into the web app, in one spelling to compare and connect with."""
    url = url.strip()
    if "://" not in url:
        url = f"http://{url}"
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise JellyfinError(BAD_URL) from None
    scheme, host = parts.scheme.lower(), parts.hostname
    if (scheme not in ("http", "https") or not host or parts.username is not None or parts.query
            or parts.fragment or len(url) > 300 or not url.isascii() or not url.isprintable() or " " in url):
        raise JellyfinError(BAD_URL)
    host = f"[{host}]" if ":" in host else host
    if port not in (None, {"http": 80, "https": 443}[scheme]):
        host = f"{host}:{port}"
    return urlunsplit((scheme, host, parts.path.rstrip("/"), "", ""))


class JellyfinClient:
    def __init__(
        self,
        url: str,
        api_key: str | None,  # None only to ask for a Quick Connect code
        *,
        device_id: str = "spanglisher",
        timeout: float = 10.0,
        connect_timeout: float = 3.0,
        page_size: int = 500,
        transport: httpx.BaseTransport | None = None,
    ):
        if urlsplit(url).scheme not in ("http", "https"):
            raise JellyfinError("JELLYFIN_URL must start with http:// or https://")
        if api_key is not None and (
                not api_key or not api_key.isascii() or not api_key.isprintable() or '"' in api_key):
            raise JellyfinError("JELLYFIN_API_KEY has characters an API key cannot contain")
        self.url = without_credentials(url.rstrip("/"))
        self.page_size = page_size
        token = f'Token="{api_key}", ' if api_key else ""
        header = (
            f'MediaBrowser {token}Client="Spanglisher", Device="spanglisher", '
            f'DeviceId="{device_id}", Version="{CLIENT_VERSION}"'
        )
        self._state = threading.Lock()
        self._running = 0
        self._closed = False
        try:
            self._http = httpx.Client(
                base_url=url.rstrip("/"),
                headers={"Authorization": header, "Accept": "application/json"},
                timeout=httpx.Timeout(timeout, connect=connect_timeout),
                transport=transport,
            )
        except (httpx.InvalidURL, ValueError) as error:
            raise JellyfinError("JELLYFIN_URL is not a valid address") from error

    def close(self) -> None:
        """Close once the requests under way have ended. Later ones fail as unreachable."""
        with self._state:
            self._closed = True
            if not self._running:
                self._http.close()

    def _request(self, method: str, path: str, *, params: dict | None = None, body: dict | None = None,
                 timeout: float | None = None):
        options = {} if timeout is None else {"timeout": timeout}
        with self._state:
            if self._closed:
                raise JellyfinUnreachable("The Jellyfin connection was changed")
            self._running += 1
        try:
            response = self._http.request(method, path, params=params, json=body, **options)
        except httpx.TimeoutException:
            raise JellyfinUnreachable(f"Jellyfin did not answer in time ({self.url})") from None
        except httpx.HTTPError as error:
            raise JellyfinUnreachable(f"Cannot reach Jellyfin at {self.url} ({type(error).__name__})") from None
        finally:
            with self._state:
                self._running -= 1
                if self._closed and not self._running:
                    self._http.close()
        status = response.status_code
        if status in (401, 403):
            raise JellyfinAuthError("Jellyfin rejected the API key (see Settings, or JELLYFIN_API_KEY)")
        if status == 404:
            raise JellyfinNotFound(f"Jellyfin has no {path}")
        if response.is_redirect:
            raise JellyfinError(f"Jellyfin redirected the request; check JELLYFIN_URL ({self.url})")
        if status >= 400:
            raise JellyfinError(f"Jellyfin answered {status} to {method} {path}")
        return response

    def _json(self, path: str, expected: type, *, method: str = "GET", params: dict | None = None,
              body: dict | None = None, timeout: float | None = None):
        response = self._request(method, path, params=params, body=body, timeout=timeout)
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, expected):
            raise JellyfinError(f"{self.url} does not answer like a Jellyfin server")
        return data

    def users(self) -> list[User]:
        data = self._json("/Users", list)
        return [User(normalize_id(u["Id"]), u.get("Name") or "") for u in data if u.get("Id")]

    def resolve_user(self, name: str | None = None, users: list[User] | None = None) -> User:
        """The user called `name`, or the first one. An API key has no user of its own."""
        users = self.users() if users is None else users
        if not users:
            raise JellyfinError("Jellyfin has no users")
        if not name:
            return users[0]
        for user in users:
            if user.name.casefold() == name.casefold():
                return user
        raise JellyfinError(f"Jellyfin has no user named {name!r} (check JELLYFIN_USER)")

    def sessions(self, *, active_within_seconds: int | None = 960, timeout: float | None = None) -> list[Session]:
        params = {"activeWithinSeconds": active_within_seconds} if active_within_seconds else None
        data = self._json("/Sessions", list, params=params, timeout=timeout)
        return [_session(s) for s in data if isinstance(s, dict) and s.get("Id")]

    def send_playstate(self, session_id: str, command: str, position_ms: int | None = None) -> None:
        """`command` is play, pause or seek; seek needs `position_ms`."""
        params = None
        if command == "seek":
            params = {"seekPositionTicks": max(0, int(position_ms or 0)) * TICKS_PER_MS}
        path = f"/Sessions/{quote(session_id, safe='')}/Playing/{COMMANDS[command]}"
        self._request("POST", path, params=params, timeout=3.0)

    def items(self, user_id: str | None = None) -> list[Item]:
        """Every episode and movie with a file, page by page."""
        params: dict = {
            "recursive": "true",
            "includeItemTypes": "Episode,Movie",
            "fields": "Path,MediaStreams",
            "limit": self.page_size,
        }
        if user_id:
            params["userId"] = user_id
        found: dict[str, Item] = {}
        start = 0
        while True:
            data = self._json("/Items", dict, params={**params, "startIndex": start})
            page = data.get("Items") or []
            before = len(found)
            for entry in page:
                if entry.get("Id") and entry.get("LocationType") != "Virtual":
                    item = _item(entry)
                    found[item.id] = item
            start += len(page)
            total = data.get("TotalRecordCount")
            # `len(found) == before` stops a server that ignores startIndex from looping forever
            if not page or (total is not None and start >= total) or len(found) == before:
                return list(found.values())

    # Quick Connect: a code is asked for without a key, and once approved it becomes a session.

    def quick_connect_enabled(self) -> bool:
        return self._json("/QuickConnect/Enabled", bool)

    def quick_connect_start(self) -> tuple[str, str]:
        """(the code to show, the secret to ask about it with)."""
        data = self._json("/QuickConnect/Initiate", dict, method="POST")
        code, secret = data.get("Code"), data.get("Secret")
        if not (isinstance(code, str) and isinstance(secret, str) and code.isalnum() and len(code) <= 12):
            raise JellyfinError(f"{self.url} does not answer like a Jellyfin server")
        return code, secret

    def quick_connect_approved(self, secret: str) -> bool:
        """Raises JellyfinNotFound once the code has expired."""
        return self._json("/QuickConnect/Connect", dict, params={"secret": secret}).get("Authenticated") is True

    def quick_connect_sign_in(self, secret: str) -> tuple[str, str, bool]:
        """(session token, name of the user who approved, whether that user is an administrator)."""
        data = self._json("/Users/AuthenticateWithQuickConnect", dict, method="POST", body={"Secret": secret})
        token, user = data.get("AccessToken"), data.get("User")
        if not (isinstance(token, str) and token and isinstance(user, dict)):
            raise JellyfinError(f"{self.url} does not answer like a Jellyfin server")
        policy = user.get("Policy")
        admin = isinstance(policy, dict) and policy.get("IsAdministrator") is True
        return token, str(user.get("Name") or ""), admin

    def sign_out(self) -> None:
        self._request("POST", "/Sessions/Logout")

    def create_api_key(self, app: str) -> str:
        before = set(self._api_keys(app))
        self._request("POST", "/Auth/Keys", params={"app": app})
        new = [key for key in self._api_keys(app) if key not in before]  # the answer does not name it
        if not new:
            raise JellyfinError("Jellyfin did not hand out an API key")
        return new[-1]

    def revoke_api_key(self, key: str) -> None:
        try:
            self._request("DELETE", f"/Auth/Keys/{quote(key, safe='')}")
        except JellyfinError:
            raise JellyfinError("Jellyfin did not delete the unused API key") from None  # no key in it

    def _api_keys(self, app: str) -> list[str]:
        entries = self._json("/Auth/Keys", dict).get("Items") or []
        ours = [e for e in entries if isinstance(e, dict) and e.get("AppName") == app and e.get("AccessToken")]
        return [str(e["AccessToken"]) for e in sorted(ours, key=lambda e: str(e.get("DateCreated")))]

    def refresh_item(self, item_id: str) -> None:
        """Make Jellyfin rescan one item so it picks up a new sidecar file."""
        path = f"/Items/{quote(item_id, safe='')}/Refresh"
        self._request("POST", path, params={"metadataRefreshMode": "Default"})
