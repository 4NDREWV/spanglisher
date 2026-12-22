"""The whole product on real parts: MKV files, ffmpeg, spaCy, the real lexicon and the service.

Only Jellyfin and the Codex CLI are imitations. Skipped when the lexicon has not been built.
"""

import subprocess
import time
from pathlib import Path

import httpx
import pytest

from spanglisher import subs
from spanglisher.config import Config
from tests.fake_jellyfin import FakeJellyfin, scan, serve

ROOT = Path(__file__).parent.parent
LEXICON = ROOT / "data" / "lexicon.sqlite"
FIXTURES = Path(__file__).parent / "fixtures"

pytestmark = pytest.mark.skipif(not LEXICON.exists(), reason="run `spanglisher build-lexicon` first")


@pytest.fixture(scope="module")
def ffmpeg():
    static = pytest.importorskip("static_ffmpeg.run")
    return static.get_or_fetch_platform_executables_else_raise()


def make_episode(ffmpeg_bin: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg_bin, "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=64x64:r=1:d=200",
         "-i", FIXTURES / "dialogo_es.srt", "-i", FIXTURES / "dialogo_en.srt",
         "-map", "0:v", "-map", "1", "-map", "2", "-c:v", "mpeg4", "-c:s", "srt",
         "-metadata:s:s:0", "language=spa", "-metadata:s:s:1", "language=eng", path],
        check=True, timeout=60,
    )


def wait_for(check, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(0.2)
    raise AssertionError("timed out")


def test_quiz_on_episode_one_changes_episode_two(tmp_path, monkeypatch, ffmpeg):
    from spanglisher.service import create_app

    monkeypatch.setenv("SPANGLISHER_FFMPEG", ffmpeg[0])
    monkeypatch.setenv("SPANGLISHER_FFPROBE", ffmpeg[1])
    monkeypatch.setenv("SPANGLISHER_CODEX_BIN", str(ROOT / "tests" / "fake_codex.py"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    media, data = tmp_path / "media", tmp_path / "data"
    data.mkdir()
    (data / "lexicon.sqlite").symlink_to(LEXICON)
    videos = [media / "El búho" / f"El búho S01E0{n}.mkv" for n in (1, 2)]
    for video in videos:
        make_episode(ffmpeg[0], video)
    before = {p: p.read_bytes() for p in videos}

    fake = FakeJellyfin(scan(media, as_path="/jellyfin/tv"))
    with serve(fake.app) as jellyfin_url:
        config = Config(data_dir=data, jellyfin_url=jellyfin_url, jellyfin_api_key="test-key",
                        path_map=(("/jellyfin/tv", str(media)),), provider="codex",
                        codex_bin=str(ROOT / "tests" / "fake_codex.py"))
        with serve(create_app(config)) as url, httpx.Client(base_url=url, timeout=20) as api:
            api.put("/api/settings", json={"level": "B1", "onboarded": True}).raise_for_status()
            first, second = sorted(api.get("/api/episodes").json(), key=lambda e: e["episode"])
            for episode in (first, second):
                assert api.post(f"/api/episodes/{episode['id']}/ingest", json={}).status_code == 202

            def ready():
                episodes = api.get("/api/episodes").json()
                assert not [e["error"] for e in episodes if e["status"] == "error"]
                return all(e["status"] == "ready" for e in episodes)

            wait_for(ready)
            glossed = videos[1].with_name("El búho S01E02.Glossed.es.srt")
            original = subs.load(FIXTURES / "dialogo_es.srt")
            text = glossed.read_text(encoding="utf-8")
            assert "[" in text
            assert [c.start_ms for c in subs.parse(text, "srt")] == [c.start_ms for c in original]

            view = api.get(f"/api/episodes/{first['id']}/view").json()
            assert all(cue["en"] for cue in view["cues"])
            linked = [(c, u) for c in view["cues"] for u in c["units"] if u["en_span"]]
            assert linked
            for cue, unit in linked:
                assert cue["en"][slice(*unit["en_span"])].strip()

            def shown():
                cues = api.get(f"/api/episodes/{second['id']}/view").json()["cues"]
                return {u["key"] for c in cues for u in c["units"] if u["glossed"]}

            glossed_before = shown()
            quiz = api.get(f"/api/quiz/{first['id']}", params={"kind": "post"}).json()
            assert 10 <= len(quiz["items"]) <= 15
            answers = [{"item_id": item["item_id"], "choice": None} for item in quiz["items"]]
            result = api.post(f"/api/quiz/{quiz['quiz_id']}/answers", json={"answers": answers}).json()
            assert result["theta_after"] > result["theta_before"]

            wait_for(lambda: glossed.read_text(encoding="utf-8") != text)
            assert len(shown()) > len(glossed_before)
    assert {p: p.read_bytes() for p in videos} == before
