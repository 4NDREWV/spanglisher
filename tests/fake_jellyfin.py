"""A small imitation of the Jellyfin endpoints the service uses, for tests and browser tests.

    python -m tests.fake_jellyfin --media DIR --port 8096 [--key test-key] [--as-path /jellyfin/media]

It plays the first video it finds. Players report their position only every few seconds, as real clients
do, and at once after play, pause or seek. `GET /fake/log` lists refreshes and remote commands.
`POST /fake/approve?code=...&user=...` approves a Quick Connect code, as the user does in Jellyfin.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response

TICKS_PER_SECOND = 10_000_000
VIDEO_SUFFIXES = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".webm"}


def fake_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def header_parts(request: Request) -> dict[str, str]:
    header = request.headers.get("authorization", "")
    return dict(re.findall(r'(\w+)="([^"]*)"', header)) if header.startswith("MediaBrowser ") else {}


def make_item(path: str, name: str, *, series: str | None = None, season: int | None = None,
              episode: int | None = None, item_id: str | None = None) -> dict:
    return {
        "Id": item_id or fake_id(path),
        "Name": name,
        "Type": "Episode" if series else "Movie",
        "SeriesName": series,
        "ParentIndexNumber": season,
        "IndexNumber": episode,
        "Path": path,
        "MediaType": "Video",
        "LocationType": "FileSystem",
        "MediaStreams": [],
    }


def scan(media: Path, as_path: str | None = None) -> list[dict]:
    items = []
    for video in sorted(media.rglob("*")):
        if video.suffix.lower() not in VIDEO_SUFFIXES or not video.is_file():
            continue
        path = str(video) if as_path is None else f"{as_path.rstrip('/')}/{video.relative_to(media)}"
        match = re.search(r"(?i)s(\d+)e(\d+)", video.stem)
        series = video.parent.name if match else None
        season, episode = (int(match[1]), int(match[2])) if match else (None, None)
        items.append(make_item(path, video.stem, series=series, season=season, episode=episode))
    return items


class FakePlayer:
    """A TV playing one item. The server only knows what the player last reported."""

    def __init__(self, fake: FakeJellyfin, session_id: str, item_id: str, user: str, position_s: float,
                 paused: bool, remote: bool, can_seek: bool, device: str):
        self.fake = fake
        self.id = session_id
        self.item_id = item_id
        self.user = user
        self.device = device
        self.remote = remote
        self.can_seek = can_seek
        self.paused = paused
        self.silent = False  # True: stops checking in
        self._position = position_s
        self._since = fake.clock()
        self.report()

    def position(self) -> float:
        return self._position if self.paused else self._position + self.fake.clock() - self._since

    def report(self, at: float | None = None) -> None:
        now = self.fake.clock()
        at = now if at is None else at
        position = self._position if self.paused else self._position + at - self._since
        self.reported = (int(position * TICKS_PER_SECOND), self.paused)
        self.reported_at = at
        self.checkin = datetime.now(UTC) - timedelta(seconds=now - at)

    def _set(self, position_s: float, paused: bool) -> None:
        self._position, self._since, self.paused = position_s, self.fake.clock(), paused
        self.report()

    def pause(self) -> None:
        self._set(self.position(), True)

    def unpause(self) -> None:
        self._set(self.position(), False)

    def seek(self, position_s: float) -> None:
        self._set(position_s, self.paused)

    def to_json(self) -> dict:
        interval = self.fake.report_interval
        due = int((self.fake.clock() - self.reported_at) / interval) if interval else 1
        if due and not self.silent and not self.paused:
            self.report(self.reported_at + due * interval if interval else None)
        ticks, paused = self.reported
        item = self.fake.item(self.item_id) or {"Id": self.item_id, "Name": "?", "MediaType": "Video"}
        stamp = self.checkin.strftime("%Y-%m-%dT%H:%M:%S.%f0Z")
        return {
            "Id": self.id,
            "UserId": fake_id(self.user),
            "UserName": self.user,
            "Client": "Fake TV",
            "DeviceName": self.device,
            "NowPlayingItem": {k: item.get(k) for k in ("Id", "Name", "Type", "SeriesName", "MediaType")},
            "PlayState": {"PositionTicks": ticks, "IsPaused": paused, "CanSeek": self.can_seek},
            "LastPlaybackCheckIn": stamp,
            "LastActivityDate": stamp,
            "SupportsRemoteControl": self.remote,
            "SupportsMediaControl": self.remote,
        }


class FakeJellyfin:
    def __init__(self, items: list[dict] | None = None, *, api_key: str = "test-key",
                 users: tuple[str, ...] = ("ana", "luis"), clock: Callable[[], float] = time.monotonic,
                 report_interval: float = 5.0, admins: tuple[str, ...] = ("ana",)):
        self.items = list(items or [])
        self.api_key = api_key
        self.users = users
        self.admins = admins
        self.quick_connect = True
        self.codes: dict[str, dict] = {}  # Quick Connect secret > {code, user who approved, device}
        self.keys: list[dict] = []  # API keys made with /Auth/Keys
        self.tokens: dict[str, str] = {}  # session token > user
        self.seen: list[str] = []  # every Authorization header received, accepted or not
        self.clock = clock
        self.report_interval = report_interval
        self.players: dict[str, FakePlayer] = {}
        self.played: set[tuple[str, str]] = set()  # (user, item id)
        self.refreshed: list[str] = []
        self.commands: list[tuple[str, str, int | None]] = []
        self.requests: list[tuple[str, str, dict]] = []  # method, path, query
        self.fail_status: int | None = None
        self.delay_s = 0.0
        self._lock = threading.Lock()
        self.app = self._app()

    def item(self, item_id: str) -> dict | None:
        wanted = item_id.replace("-", "").lower()
        return next((i for i in self.items if i["Id"].replace("-", "").lower() == wanted), None)

    def approve(self, code: str, user: str = "ana") -> bool:
        found = next((r for r in self.codes.values() if r["code"] == code), None)
        if found:
            found["user"] = user
        return found is not None

    def play(self, item_id: str, *, user: str = "ana", session_id: str = "tv1", position_s: float = 0.0,
             paused: bool = False, remote: bool = True, can_seek: bool = True,
             device: str = "Living room TV") -> FakePlayer:
        player = FakePlayer(self, session_id, item_id, user, position_s, paused, remote, can_seek, device)
        self.players[session_id] = player
        return player

    def stop(self, session_id: str = "tv1") -> None:
        self.players.pop(session_id, None)

    def _app(self) -> FastAPI:
        app = FastAPI()

        @app.middleware("http")
        async def note(request: Request, call_next):
            self.seen.append(request.headers.get("authorization", ""))
            return await call_next(request)

        def auth(request: Request) -> None:
            token = header_parts(request).get("Token")
            known = {self.api_key, *self.tokens, *(key["AccessToken"] for key in self.keys)}
            if token not in known:
                raise HTTPException(401, "bad token")
            self.requests.append((request.method, request.url.path, dict(request.query_params)))
            if self.delay_s:
                time.sleep(self.delay_s)
            if self.fail_status:
                raise HTTPException(self.fail_status, "made to fail")

        protected = [Depends(auth)]

        def elevated(request: Request) -> None:
            auth(request)
            user = self.tokens.get(header_parts(request)["Token"])
            if user is not None and user not in self.admins:  # API keys are administrators
                raise HTTPException(403, "not an administrator")

        administrators = [Depends(elevated)]

        @app.get("/QuickConnect/Enabled")
        def quick_connect_enabled():
            return self.quick_connect

        @app.post("/QuickConnect/Initiate")
        def initiate(request: Request):
            self.requests.append((request.method, request.url.path, dict(request.query_params)))
            device = header_parts(request)
            if not all(device.get(name) for name in ("Client", "Device", "DeviceId", "Version")):
                raise HTTPException(400, "which device?")
            if not self.quick_connect:
                raise HTTPException(401, "Quick connect is disabled")
            secret, code = secrets.token_hex(32).upper(), str(100_000 + secrets.randbelow(900_000))
            self.codes[secret] = {"code": code, "user": None, "device": device["DeviceId"]}
            return {"Secret": secret, "Code": code, "Authenticated": False}

        @app.get("/QuickConnect/Connect")
        def connect(request: Request, secret: str):
            self.requests.append((request.method, request.url.path, {}))
            if secret not in self.codes:
                raise HTTPException(404, "Unknown secret")
            found = self.codes[secret]
            return {"Secret": secret, "Code": found["code"], "Authenticated": found["user"] is not None}

        @app.post("/Users/AuthenticateWithQuickConnect")
        def authenticate(body: dict):
            found = self.codes.get(body.get("Secret"))
            if not found or not found["user"]:
                raise HTTPException(404, "Unable to find request")
            token, user = secrets.token_hex(16), found["user"]
            self.tokens[token] = user
            policy = {"IsAdministrator": user in self.admins}
            return {"AccessToken": token, "User": {"Id": fake_id(user), "Name": user, "Policy": policy}}

        @app.post("/Sessions/Logout", dependencies=protected, status_code=204)
        def sign_out(request: Request):
            self.tokens.pop(header_parts(request)["Token"], None)
            return Response(status_code=204)

        @app.get("/Auth/Keys", dependencies=administrators)
        def api_keys():
            return {"Items": self.keys, "TotalRecordCount": len(self.keys)}

        @app.post("/Auth/Keys", dependencies=administrators, status_code=204)
        def create_key(name: str = Query(alias="app")):
            created = datetime.now(UTC).isoformat()
            self.keys.append({"AccessToken": secrets.token_hex(16), "AppName": name, "DateCreated": created})
            return Response(status_code=204)

        @app.delete("/Auth/Keys/{key}", dependencies=administrators, status_code=204)
        def revoke_key(key: str):
            self.keys = [entry for entry in self.keys if entry["AccessToken"] != key]
            return Response(status_code=204)

        @app.post("/fake/approve")
        def approve(code: str, user: str = "ana"):
            return {"approved": self.approve(code, user)}

        @app.get("/Users", dependencies=protected)
        def users():
            return [{"Id": fake_id(name), "Name": name} for name in self.users]

        @app.get("/Items", dependencies=protected)
        def items(userId: str = "", startIndex: int = 0, limit: int | None = None):
            user = next((n for n in self.users if fake_id(n) == userId), None)
            page = self.items[startIndex:] if limit is None else self.items[startIndex : startIndex + limit]
            return {
                "Items": [{**i, "UserData": {"Played": (user, i["Id"]) in self.played}} for i in page],
                "TotalRecordCount": len(self.items),
                "StartIndex": startIndex,
            }

        @app.get("/Sessions", dependencies=protected)
        def sessions():
            with self._lock:
                return [player.to_json() for player in self.players.values()]

        @app.post("/Items/{item_id}/Refresh", dependencies=protected, status_code=204)
        def refresh(item_id: str):
            if not self.item(item_id):
                raise HTTPException(404)
            self.refreshed.append(item_id)
            return Response(status_code=204)

        @app.post("/Sessions/{session_id}/Playing/{command}", dependencies=protected, status_code=204)
        def playstate(session_id: str, command: str, seekPositionTicks: int | None = None):
            player = self.players.get(session_id)
            if player is None:
                raise HTTPException(404)
            self.commands.append((session_id, command, seekPositionTicks))
            with self._lock:
                if command == "Pause":
                    player.pause()
                elif command == "Unpause":
                    player.unpause()
                elif command == "Seek" and seekPositionTicks is not None:
                    player.seek(seekPositionTicks / TICKS_PER_SECOND)
            return Response(status_code=204)

        @app.get("/fake/log")
        def log():
            return {"refreshed": self.refreshed, "commands": self.commands}

        return app


@contextmanager
def serve(app: FastAPI) -> Iterator[str]:
    """Run an app on a free local port; yields its URL."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("fake server did not start")
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(5)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fake Jellyfin server")
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--key", default="test-key")
    parser.add_argument("--as-path", help="report video paths under this folder instead of --media")
    args = parser.parse_args(argv)
    fake = FakeJellyfin(scan(args.media.absolute(), args.as_path), api_key=args.key)
    if fake.items:
        fake.play(fake.items[0]["Id"])
    print(f"fake Jellyfin: {len(fake.items)} items, API key {args.key!r}, http://{args.host}:{args.port}")
    uvicorn.run(fake.app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
