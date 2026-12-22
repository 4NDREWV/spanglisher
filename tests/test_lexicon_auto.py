"""`serve` building a missing dictionary. Downloads are faked from the entries of test_lexicon."""

from __future__ import annotations

import fcntl
import gzip
import http.server
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spanglisher import lexicon_build
from spanglisher.config import Config
from spanglisher.jobs import LexiconBuilder
from spanglisher.learner import LEVEL_RANKS
from spanglisher.lexicon import Lexicon
from spanglisher.service import create_app
from tests.test_lexicon import ENTRIES, FREQ
from tests.test_llm import _running
from tests.test_service import FakeRunner, engine, listing, touch, wait_for

ROOT = Path(__file__).parent.parent
DOWNLOADS = ("kaikki.org-dictionary-Spanish.jsonl.gz", "es_full.txt")


def fake_download(url: str, dest: Path, progress) -> Path:
    if url == lexicon_build.KAIKKI_URL:
        with gzip.open(dest, "wt", encoding="utf-8") as handle:
            handle.writelines(json.dumps(e) + "\n" for e in ENTRIES)
    else:
        dest.write_text("".join(f"{w} {c}\n" for w, c in FREQ.items()), encoding="utf-8")
    return dest


# The builder's child process, with the downloads faked. {before} runs first.
CHILD = """
import os, signal, sys, time
from pathlib import Path
from spanglisher import lexicon_build
from tests.test_lexicon_auto import fake_download
lexicon_build._download = fake_download
folder = Path(sys.argv[1]).parent
def wait_for_go():
    while not (folder / "go").exists():
        time.sleep(0.02)
{before}
from spanglisher.cli import main
sys.exit(main(["_build-lexicon", sys.argv[1]]))
"""


def builder(path: Path, before: str = "", **options) -> LexiconBuilder:
    return LexiconBuilder(path, [sys.executable, "-c", CHILD.format(before=before)], **options)


@pytest.fixture(autouse=True)
def importable(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT))  # for the child


@pytest.fixture
def quiet_downloads(monkeypatch):
    monkeypatch.setattr(lexicon_build, "_download", fake_download)


def test_a_missing_dictionary_is_built_and_the_downloads_deleted(tmp_path, quiet_downloads):
    out = tmp_path / "lexicon.sqlite"
    lexicon_build.build(out, progress=lambda _: None)  # `spanglisher build-lexicon` keeps them
    assert all((tmp_path / name).exists() for name in DOWNLOADS)
    out.unlink()
    lexicon_build.build_if_missing(out, progress=lambda _: None)
    assert Lexicon(out).forms("casas")
    assert not any((tmp_path / name).exists() for name in DOWNLOADS)


def test_an_existing_dictionary_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(lexicon_build, "_download", lambda *a: pytest.fail("must not download"))
    out = tmp_path / "lexicon.sqlite"
    out.write_bytes(b"there")
    (tmp_path / "es_full.txt").write_text("kept")
    lexicon_build.build_if_missing(out, progress=lambda _: None)
    assert out.read_bytes() == b"there" and (tmp_path / "es_full.txt").exists()


def test_a_second_build_waits_for_the_first(tmp_path, monkeypatch):
    monkeypatch.setattr(lexicon_build, "_download", lambda *a: pytest.fail("must not download"))
    out = tmp_path / "lexicon.sqlite"
    said: list[str] = []
    with (tmp_path / "lexicon.sqlite.lock").open("a") as lock:  # as a build in another process holds it
        fcntl.flock(lock, fcntl.LOCK_EX)
        second = threading.Thread(target=lexicon_build.build_if_missing, args=(out,),
                                  kwargs={"progress": said.append})
        second.start()
        time.sleep(0.3)
        assert second.is_alive() and said
        out.write_bytes(b"built by the first")
    second.join(5)
    assert not second.is_alive() and out.read_bytes() == b"built by the first"


def test_a_broken_download_is_deleted_so_that_the_next_try_fetches_it_again(tmp_path, monkeypatch):
    def broken(url, dest, progress):
        dest.write_bytes(b"<html>not a dictionary</html>")
        return dest

    monkeypatch.setattr(lexicon_build, "_download", broken)
    with pytest.raises(gzip.BadGzipFile):
        lexicon_build.build_if_missing(tmp_path / "lexicon.sqlite", progress=lambda _: None)
    assert not (tmp_path / "lexicon.sqlite").exists()
    assert not any((tmp_path / name).exists() for name in DOWNLOADS)


def test_a_download_cut_short_is_not_taken_for_the_whole_file(tmp_path):
    class Short(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"half of it")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Short)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(OSError, match="stopped early"):
            lexicon_build._download(f"http://127.0.0.1:{server.server_port}/x", tmp_path / "x", lambda _: None)
    finally:
        server.shutdown()
        server.server_close()
    assert not (tmp_path / "x").exists() and (tmp_path / "x.part").read_bytes() == b"half of it"


def test_the_app_stays_usable_while_the_dictionary_is_built(tmp_path):
    config = Config(data_dir=tmp_path / "data", media_dir=tmp_path / "media")
    touch(tmp_path / "media" / "Show" / "Show.S01E01.mkv")
    app = create_app(config, runner=FakeRunner(), lexicon_builder=builder(config.lexicon_path, "wait_for_go()"),
                     codex=engine(), claude=engine(installed=False), web_dir=tmp_path / "no-web",
                     rerender_delay_s=60)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert (health["ok"], health["lexicon"], health["lexicon_status"], health["lexicon_error"]) == (
            False, False, "building", None)
        assert client.get("/api/settings").status_code == 200
        changed = client.put("/api/settings", json={"level": "B2", "onboarded": True})
        assert changed.status_code == 200 and changed.json()["level"] == "B2"
        episode = listing(client)[1]
        for response in (client.post(f"/api/episodes/{episode['id']}/ingest"), client.get("/api/placement")):
            assert response.status_code == 503
            assert response.json()["detail"] == "The dictionary is being built. This takes a few minutes."

        (config.data_dir / "go").touch()
        wait_for(lambda: client.get("/api/health").json()["lexicon_status"] == "ready", timeout=20)
        assert client.get("/api/health").json()["ok"] is True
        services = app.state.services
        assert services.learner.theta == services.lexicon.zipf_at_rank(LEVEL_RANKS["B2"])
        assert client.post(f"/api/episodes/{episode['id']}/ingest").status_code == 202


def test_a_failed_build_is_shown_and_tried_again(tmp_path):
    out = tmp_path / "lexicon.sqlite"
    first_time = """
if not (folder / "failed-once").exists():
    (folder / "failed-once").touch()
    print("OSError: no space left")
    sys.exit(1)
wait_for_go()
"""
    building = builder(out, first_time, retry_s=1.0)
    building.start()
    try:
        assert wait_for(lambda: building.state()[0] == "failed" and building.state(), timeout=20) == (
            "failed", "OSError: no space left")
        (tmp_path / "go").touch()
        wait_for(lambda: building.state() == ("ready", None), timeout=20)
    finally:
        building.stop()
    assert LexiconBuilder(out).retry_s == 600


def test_a_failed_build_is_reported_by_the_endpoints(tmp_path):
    config = Config(data_dir=tmp_path / "data", media_dir=tmp_path / "media")
    failing = builder(config.lexicon_path, 'os.kill(os.getpid(), signal.SIGKILL)')
    app = create_app(config, lexicon_builder=failing, codex=engine(), claude=engine(installed=False),
                     web_dir=tmp_path / "no-web")
    with TestClient(app) as client:
        health = wait_for(lambda: (found := client.get("/api/health").json())["lexicon_status"] == "failed"
                          and found, timeout=20)
        assert health["lexicon_error"] == "The build was killed, probably because memory ran out"
        response = client.get("/api/placement")
        assert response.status_code == 503 and "could not be built" in response.json()["detail"]
        assert client.get("/api/settings").status_code == 200


def test_stopping_ends_the_build_without_a_half_written_dictionary(tmp_path):
    out = tmp_path / "lexicon.sqlite"
    stuck = """
def hang(*args):
    (folder / "pid").write_text(str(os.getpid()))
    time.sleep(60)
lexicon_build._read_freq = hang
"""
    building = builder(out, stuck)
    building.start()
    pid = int(wait_for(lambda: (tmp_path / "pid").exists() and (tmp_path / "pid").read_text(), timeout=20))
    assert (tmp_path / "lexicon.sqlite.tmp").exists()  # half written
    started = time.monotonic()
    building.stop()
    assert time.monotonic() - started < 10 and not _running(pid) and not out.exists()
