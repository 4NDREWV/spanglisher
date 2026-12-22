"""Connecting Jellyfin from the web app, against tests/fake_jellyfin.py."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient

from spanglisher import cli, connection
from spanglisher.config import Config, parse_path_map
from spanglisher.jellyfin import JellyfinClient, JellyfinUnreachable, check_url
from spanglisher.library import NOT_UNDER_MEDIA, JellyfinLibrary, jellyfin_folder
from tests.fake_jellyfin import FakeJellyfin, make_item, serve
from tests.test_service import FakeRunner, analyze, listing, make_app, touch, wait_for


def server(prefix: str = "/data/tv", **options) -> FakeJellyfin:
    """A Jellyfin that calls the media folder `prefix`."""
    items = [make_item(f"{prefix}/Show/Show.S01E0{n}.mkv", f"Part {n}", series="Show", season=1, episode=n)
             for n in (1, 2)]
    return FakeJellyfin(items, **options)


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch):
    monkeypatch.setattr(connection, "_POLL_S", 0.05)


@pytest.fixture
def media(tmp_path) -> Path:
    for n in (1, 2):
        touch(tmp_path / "media" / "Show" / f"Show.S01E0{n}.mkv")
    return tmp_path / "media"


@pytest.fixture
def jf() -> FakeJellyfin:
    return server()


@pytest.fixture
def url(jf):
    with serve(jf.app) as url:
        yield url


def config_of(tmp_path: Path, **options) -> Config:
    return Config(data_dir=tmp_path / "data", media_dir=tmp_path / "media", **options)


@pytest.fixture
def client(tmp_path, media):
    with TestClient(make_app(tmp_path, FakeRunner(), config_of(tmp_path))) as client:
        yield client


def status(client) -> dict:
    response = client.get("/api/jellyfin")
    assert response.status_code == 200, response.text
    return response.json()


def connected(client) -> dict:
    """The status, once the checks have answered."""
    return wait_for(lambda: (found := status(client))["connected"] and found["media"]["ok"] is not None
                    and not found["checking"] and found)


def pairing(client, state: str) -> dict:
    return wait_for(lambda: (found := status(client)["pairing"]) and found["state"] == state and found)


def saved(tmp_path: Path) -> dict | None:
    path = tmp_path / "data" / "jellyfin.json"
    return json.loads(path.read_text()) if path.exists() else None


def refused(client, body: dict, message: str) -> None:
    response = client.put("/api/jellyfin", json=body)
    assert response.status_code == 422 and message in response.json()["detail"], response.text


def test_nothing_is_connected_at_first(client):
    assert status(client) == {
        "configured": False, "connected": False, "checking": False, "reason": None,
        "url": "http://localhost:8096", "user": None, "users": [], "source": None,
        "media": {"ok": None, "detail": None}, "pairing": None,
    }


def test_pairing_ends_with_an_api_key_of_our_own(client, jf, url, tmp_path, media, caplog):
    caplog.set_level(logging.DEBUG)
    assert all(e["id"].startswith("f") for e in client.get("/api/episodes").json())  # the folder
    response = client.post("/api/jellyfin/pair", json={"url": url})
    assert response.status_code == 202
    started = response.json()["pairing"]
    assert started["state"] == "waiting" and started["code"] and started["error"] is None
    assert client.post("/api/jellyfin/pair", json={"url": f"{url}/"}).json()["pairing"] == started
    assert [path for _, path, _ in jf.requests].count("/QuickConnect/Initiate") == 1
    (secret,) = jf.codes

    assert jf.approve(started["code"])
    assert pairing(client, "done") == {"state": "done", "code": None, "error": None}
    found = connected(client)
    assert (found["source"], found["url"], found["user"], found["users"]) == ("web", url, "ana", ["ana", "luis"])
    assert found["media"] == {"ok": True, "detail": None} and found["configured"] is True
    (key,) = jf.keys
    assert key["AppName"] == "Spanglisher" and jf.tokens == {}  # the pairing session has ended
    assert saved(tmp_path) == {"url": url, "api_key": key["AccessToken"], "user": "ana"}
    assert (tmp_path / "data" / "jellyfin.json").stat().st_mode & 0o777 == 0o600

    episodes = listing(client)  # without a restart, and with Jellyfin's paths found under the media folder
    assert [e["title"] for e in episodes.values()] == ["Part 1", "Part 2"]
    analyze(client, episodes[1])
    assert listing(client)[1]["status"] == "ready"
    assert (media / "Show" / "Show.S01E01.Glossed.es.srt").is_file()
    assert client.get("/api/health").json()["jellyfin"] == {"configured": True, "connected": True,
                                                           "reason": None}

    told = client.get("/api/jellyfin").text + response.text + caplog.text
    for secret_thing in (key["AccessToken"], secret, "test-key"):
        assert secret_thing not in told


def test_only_an_administrator_can_approve(client, jf, url, tmp_path):
    code = client.post("/api/jellyfin/pair", json={"url": url}).json()["pairing"]["code"]
    jf.approve(code, "luis")
    error = pairing(client, "failed")["error"]
    assert "luis is not a Jellyfin administrator" in error
    assert saved(tmp_path) is None and jf.keys == [] and jf.tokens == {}
    assert status(client)["configured"] is False


def test_quick_connect_turned_off_points_to_an_api_key(client, jf, url):
    jf.quick_connect = False
    response = client.post("/api/jellyfin/pair", json={"url": url})
    assert response.status_code == 202
    found = response.json()["pairing"]
    assert (found["state"], found["code"]) == ("failed", None)
    assert "turned off" in found["error"] and "API key" in found["error"]


def test_a_server_that_is_not_there_fails_the_pairing(client):
    found = client.post("/api/jellyfin/pair", json={"url": "http://127.0.0.1:1"}).json()["pairing"]
    assert found["state"] == "failed" and "Cannot reach Jellyfin" in found["error"]


def test_a_cancelled_pairing_saves_nothing(client, jf, url, tmp_path):
    code = client.post("/api/jellyfin/pair", json={"url": url}).json()["pairing"]["code"]
    response = client.delete("/api/jellyfin/pair")
    assert response.status_code == 200 and response.json()["pairing"] is None
    jf.approve(code)
    asked = len(jf.requests)
    time.sleep(0.3)
    assert len(jf.requests) == asked and saved(tmp_path) is None and jf.keys == []


@pytest.mark.parametrize("how", ["cancel", "broken"])
def test_an_api_key_that_is_not_used_is_revoked(client, jf, url, tmp_path, monkeypatch, how):
    services, create = client.app.state.services, JellyfinClient.create_api_key

    def created(session, app):
        key = create(session, app)
        if how == "cancel":  # just as DELETE /api/jellyfin/pair would
            services.setup._pairing.cancelled.set()
        else:
            jf.users = ()  # so that the connection made with the key does not work
        return key

    monkeypatch.setattr(JellyfinClient, "create_api_key", created)
    code = client.post("/api/jellyfin/pair", json={"url": url}).json()["pairing"]["code"]
    jf.approve(code)
    pairing(client, "done" if how == "cancel" else "failed")
    wait_for(lambda: jf.tokens == {})
    assert jf.keys == [] and saved(tmp_path) is None and status(client)["configured"] is False


def test_an_expired_code_is_reported(client, jf, url):
    client.post("/api/jellyfin/pair", json={"url": url})
    jf.codes.clear()  # as Jellyfin does after ten minutes
    assert "expired" in pairing(client, "failed")["error"]


def test_a_pasted_key_is_tried_before_it_is_saved(client, jf, url, tmp_path):
    refused(client, {"url": url, "api_key": "wrong"}, "rejected the API key")
    refused(client, {"url": url, "api_key": 'no"quotes'}, "API key cannot contain")
    refused(client, {"url": url}, "Paste an API key")
    refused(client, {"url": url, "api_key": "test-key", "user": "nobody"}, "no user named 'nobody'")
    refused(client, {"url": "http://127.0.0.1:1", "api_key": "test-key"}, "Cannot reach Jellyfin")
    refused(client, {}, "Give a url")
    assert saved(tmp_path) is None and status(client)["configured"] is False

    response = client.put("/api/jellyfin", json={"url": url, "api_key": " test-key "})
    assert response.status_code == 200 and "test-key" not in response.text
    assert connected(client)["user"] == "ana"
    assert client.put("/api/jellyfin", json={"user": "Luis"}).status_code == 200
    assert connected(client)["user"] == "luis" and saved(tmp_path)["api_key"] == "test-key"
    assert client.put("/api/jellyfin", json={"url": f"{url}/"}).status_code == 200  # the same address
    assert saved(tmp_path) == {"url": url, "api_key": "test-key", "user": "Luis"}
    client.put("/api/jellyfin", json={"user": None})
    assert connected(client)["user"] == "ana"


def test_something_else_at_the_address(client):
    with serve(FastAPI()) as other:
        refused(client, {"url": other, "api_key": "test-key"}, "does not answer like a Jellyfin server")


@pytest.mark.parametrize("source", ["web", "env"])
def test_a_key_is_never_sent_to_another_address(tmp_path, media, jf, url, source):
    other = server(api_key="other-key")
    options = {"jellyfin_url": url, "jellyfin_api_key": "test-key"} if source == "env" else {}
    with serve(other.app) as other_url, TestClient(
            make_app(tmp_path, FakeRunner(), config_of(tmp_path, **options))) as client:
        if source == "web":
            assert client.put("/api/jellyfin", json={"url": url, "api_key": "test-key"}).status_code == 200
        refused(client, {"url": other_url}, "needs its own API key")
        refused(client, {"url": other_url, "user": "ana"}, "needs its own API key")
        client.post("/api/jellyfin/pair", json={"url": other_url})
        client.delete("/api/jellyfin/pair")
        assert connected(client)["url"] == url
        assert other.seen and not any("test-key" in header for header in other.seen)
        assert client.put("/api/jellyfin", json={"url": other_url, "api_key": "other-key"}).status_code == 200
        assert connected(client)["url"] == other_url


def test_redirects_are_not_followed(client, jf, url):
    away = FastAPI()

    @away.api_route("/{path:path}", methods=["GET", "POST"])
    def elsewhere(path: str):
        return Response(status_code=307, headers={"Location": f"{url}/{path}"})

    with serve(away) as away_url:
        refused(client, {"url": away_url, "api_key": "test-key"}, "redirected")
        found = client.post("/api/jellyfin/pair", json={"url": away_url}).json()["pairing"]
    assert found["state"] == "failed" and "redirected" in found["error"]
    assert jf.seen == []


@pytest.mark.parametrize("address", [
    "ftp://server", "http://user:secret@server:8096", "http://@server", "http://", "javascript://alert(1)",
    "http://server/?key=1", "http://server/#x", "http://server:99999", "http://ser ver",
])
def test_only_plain_web_addresses_are_accepted(client, address):
    for response in (client.put("/api/jellyfin", json={"url": address, "api_key": "k"}),
                     client.post("/api/jellyfin/pair", json={"url": address})):
        assert response.status_code == 422 and "http or https" in response.json()["detail"], address
        assert "secret" not in response.text


def test_addresses_are_compared_in_one_spelling():
    assert check_url("Server.Local:8096/") == "http://server.local:8096"
    assert check_url("HTTPS://server:443/jellyfin/") == "https://server/jellyfin"
    assert check_url("http://[::1]:8096") == "http://[::1]:8096"


def test_the_variables_apply_until_the_web_app_says_otherwise(tmp_path, media, url):
    config = config_of(tmp_path, jellyfin_url=url, jellyfin_api_key="test-key", jellyfin_user="luis")
    with TestClient(make_app(tmp_path, FakeRunner(), config)) as client:
        found = connected(client)
        assert (found["source"], found["user"]) == ("env", "luis")
        assert client.put("/api/jellyfin", json={"user": "ana"}).status_code == 200
        assert (connected(client)["source"], saved(tmp_path)["url"]) == ("web", url)
    with TestClient(make_app(tmp_path, FakeRunner(), config)) as client:
        assert (connected(client)["source"], connected(client)["user"]) == ("web", "ana")  # kept
        response = client.delete("/api/jellyfin")
        assert response.status_code == 200 and saved(tmp_path) is None
        assert (connected(client)["source"], connected(client)["user"]) == ("env", "luis")
    (tmp_path / "data" / "jellyfin.json").write_text('{"url": 1}')
    with TestClient(make_app(tmp_path, FakeRunner(), config)) as client:
        assert connected(client)["source"] == "env"


def test_connecting_and_forgetting_swap_the_library(client, url):
    services = client.app.state.services
    assert client.put("/api/jellyfin", json={"url": url, "api_key": "test-key"}).status_code == 200
    old = services.jellyfin
    assert listing(client)[1]["title"] == "Part 1"
    assert client.delete("/api/jellyfin").json()["configured"] is False
    assert old._http.is_closed and services.monitor is None
    assert listing(client)[1]["id"].startswith("f")
    assert client.get("/api/playback").json()["reason"].startswith("No playback connection")


def test_the_connection_can_change_while_a_job_runs(client, url, tmp_path, media):
    client.put("/api/jellyfin", json={"url": url, "api_key": "test-key"})
    services, release, runner = client.app.state.services, threading.Event(), FakeRunner()

    def slow(request, progress):
        assert release.wait(10)
        return runner(request, progress)

    services.jobs.runner = slow
    episode = listing(client)[1]
    client.post(f"/api/episodes/{episode['id']}/ingest")
    wait_for(lambda: listing(client)[1]["status"] == "analyzing")
    assert client.delete("/api/jellyfin").status_code == 200
    release.set()
    assert services.jobs.wait_idle()
    assert services.jobs.state(episode["id"]).status == "ready"
    assert (media / "Show" / "Show.S01E01.Glossed.es.srt").is_file()


def test_a_client_is_closed_only_after_its_requests(jf, url):
    jf.delay_s = 0.5
    client, found = JellyfinClient(url, "test-key"), []
    asking = threading.Thread(target=lambda: found.append(client.users()))
    asking.start()
    wait_for(lambda: jf.requests)
    client.close()
    assert not client._http.is_closed
    asking.join(10)
    assert [user.name for user in found[0]] == ["ana", "luis"] and client._http.is_closed
    with pytest.raises(JellyfinUnreachable, match="was changed"):
        client.users()


@pytest.mark.parametrize("path, under, folder", [
    ("/data/tv/Show/a.mkv", "Show/a.mkv", "/data/tv"),
    ("/data/tv/Show/a.mkv", "tv/Show/a.mkv", "/data"),
    ("/tv/Show/a.mkv", "tv/Show/a.mkv", "/"),
    ("D:\\TV\\Show\\a.mkv", "Show/a.mkv", "D:/TV"),
    ("/data/tv/Show/a.mkv", "other.mkv", None),
    ("/data/tv/../Show/a.mkv", "Show/a.mkv", None),
])
def test_the_jellyfin_folder_is_found_by_its_files(tmp_path, path, under, folder):
    touch(tmp_path / under)
    assert jellyfin_folder(path, tmp_path) == folder


def test_paths_are_mapped_and_checked(tmp_path, media):
    jf = server()
    touch(tmp_path / "elsewhere" / "Show" / "Show.S01E01.mkv")
    with serve(jf.app) as url:
        client = JellyfinClient(url, "test-key")

        def library(**options) -> JellyfinLibrary:
            found = JellyfinLibrary(client, media_dir=media, **options)
            found.episodes()
            return found

        explicit = library(path_map=parse_path_map(f"/data/tv={tmp_path / 'elsewhere'}"))
        assert [e.video_path for e in explicit.episodes()] == [
            tmp_path / "elsewhere" / "Show" / "Show.S01E01.mkv",  # the path map wins where it works
            media / "Show" / "Show.S01E02.mkv",
        ]
        assert explicit.media == (True, None)
        (media / "Show" / "Show.S01E02.mkv").unlink()
        assert library().media == (True, "1 of 2 videos checked were not found under the media folder.")
        (media / "Show" / "Show.S01E01.mkv").unlink()
        assert library().media == (False, NOT_UNDER_MEDIA)
        jf.items = []
        assert library().media == (None, "Jellyfin lists no videos yet.")
        client.close()


def test_the_doctor_checks_the_connection_the_app_saved(tmp_path, media, jf, url):
    config = config_of(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "jellyfin.json").write_text(
        json.dumps({"url": url, "api_key": "test-key", "user": None}))
    checks = cli.check_jellyfin(config)
    assert [(c.name, c.status) for c in checks] == [("Jellyfin", "OK")], checks
