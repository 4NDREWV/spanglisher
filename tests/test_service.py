"""The API, the job queue and the writing of glossed files.

The lexicon and the analysis (spaCy, LLM) are stubbed; learner, gloss decisions, rendering and quizzes
are the real ones.
"""

import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spanglisher import jobs as jobs_module
from spanglisher import llm
from spanglisher.config import Config, parse_path_map
from spanglisher.jobs import (
    AnalysisFailed,
    AnalysisRequest,
    Debouncer,
    SubprocessRunner,
    describe_failure,
    retry_after_seconds,
    run_analysis,
)
from spanglisher.lexicon import Sense
from spanglisher.llm import LLMError, LLMNotLoggedIn, LLMRateLimited, LLMUnavailable
from spanglisher.models import AnalysisInfo, Bundle, BundleCue, EpisodeInfo, Morph, Token, Unit
from spanglisher.service import create_app, describe_verb
from tests.fake_jellyfin import FakeJellyfin, fake_id, make_item, serve


class StubLexicon:
    """Just enough for the learner and the quizzes: 240 made-up words over Zipf 3 to 6."""

    def __init__(self, path=None):
        syllables = [c + v for c in "bdfgklmnprtv" for v in "aiou"]
        rng = random.Random(1)
        self.entries = {}
        for i in range(240):
            word = "".join(rng.choice(syllables) for _ in range(3))
            pos = ("NOUN", "VERB", "ADJ", "ADV")[i % 4]
            gloss = "".join(rng.choice(syllables) for _ in range(2)) + "k"
            self.entries[word, pos] = (3.0 + 3.0 * ((i * 37) % 240) / 240, f"to {gloss}" if pos == "VERB" else gloss)

    def zipf_at_rank(self, rank):
        return 7.4 - 0.9 * math.log10(max(1, rank))

    def lemma_zipf(self, lemma, pos=None):
        return max((z for (w, p), (z, _) in self.entries.items() if w == lemma and pos in (None, p)), default=0.0)

    def zipf(self, surface):
        return self.lemma_zipf(surface)

    def senses(self, lemma, pos=None):
        if lemma == "paquete":
            return [Sense("package", ()), Sense("packet", ("Spain",))]
        return [Sense(g, ()) for (w, p), (_, g) in self.entries.items() if w == lemma and pos in (None, p)]

    def sample_lemmas(self, zipf_lo, zipf_hi, pos, limit, seed):
        rows = sorted(
            (w, p, z) for (w, p), (z, _) in self.entries.items() if zipf_lo <= z <= zipf_hi and pos in (None, p)
        )
        return random.Random(seed).sample(rows, min(limit, len(rows)))

    def forms(self, form):
        return []

    def phrases(self):
        return {}

    def is_false_friend(self, lemma):
        return False


LINES = ["Deja el paquete en la esquina.", "Vendrán mañana."]
HARD = {
    "paquete": {"lemma": "paquete", "pos": "NOUN", "gloss": "package", "z": 3.0},
    "esquina": {"lemma": "esquina", "pos": "NOUN", "gloss": "corner", "z": 3.2},
    "Vendrán": {
        "lemma": "venir", "pos": "VERB", "gloss": "will come", "z": 3.4, "form_key": "Ind.Fut.irregular",
        "form_difficulty": 0.7, "morph": Morph(verb_form="Fin", mood="Ind", tense="Fut", person=3, number="Plur"),
    },
}


def make_bundle(info: EpisodeInfo, translated: bool = True) -> Bundle:
    cues, units = [], []
    for cue_id, text in enumerate(LINES, 1):
        tokens = [
            Token(i=i, text=m[0], start=m.start(), end=m.end(), lemma=m[0].lower(), pos="X",
                  is_word=m[0][0].isalnum())
            for i, m in enumerate(re.finditer(r"\w+|[^\w\s]", text))
        ]
        cues.append(BundleCue(id=cue_id, start_ms=cue_id * 5000, end_ms=cue_id * 5000 + 4000, es=text,
                              en=f"English {cue_id}" if translated else "", tokens=tokens))
        for token in tokens:
            if not token.is_word:
                continue
            spec = dict(HARD.get(token.text) or {"lemma": token.lemma, "pos": "DET", "z": 7.0})
            z = spec.pop("z")
            units.append(Unit(
                id=f"{cue_id}:{token.i}-{token.i + 1}", cue_id=cue_id, token_start=token.i,
                token_end=token.i + 1, surface=token.text, key=f"{spec['lemma']}|{spec['pos']}",
                dictionary_form=spec["lemma"], zipf=z, z_eff=z,
                skip_reason=None if token.text in HARD else "function", **spec,
            ))
    analysis = AnalysisInfo(provider="test", created_at="2026-12-22T00:00:00")
    return Bundle(episode=info, analysis=analysis, cues=cues, units=units)


class FakeRunner:
    def __init__(self):
        self.requests: list[AnalysisRequest] = []
        self.failures: list[Exception] = []

    def __call__(self, request, progress):
        self.requests.append(request)
        if self.failures:
            raise self.failures.pop(0)
        progress(1, 2)
        return make_bundle(request.episode)


def wait_for(check, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)
    return value


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"video")
    return path


@pytest.fixture
def media(tmp_path):
    for number in (1, 2):
        touch(tmp_path / "media" / "Show" / f"Show.S01E0{number}.mkv")
    return tmp_path / "media"


@pytest.fixture
def runner():
    return FakeRunner()


def engine(reason="not logged in", installed=True):
    """A provider that is not logged in, as the service sees it."""
    return types.SimpleNamespace(installed=lambda: installed, check=lambda: (False, reason))


def make_app(tmp_path, runner, config=None, **overrides):
    config = config or Config(data_dir=tmp_path / "data", media_dir=tmp_path / "media")
    overrides.setdefault("web_dir", tmp_path / "no-web")
    overrides.setdefault("rerender_delay_s", 60)  # tests flush it
    overrides.setdefault("codex", engine())
    overrides.setdefault("claude", engine("Claude Code is not installed", installed=False))
    return create_app(config, lexicon=StubLexicon(), runner=runner, **overrides)


@pytest.fixture
def client(tmp_path, media, runner):
    with TestClient(make_app(tmp_path, runner)) as client:
        yield client


def services(client):
    return client.app.state.services


def listing(client) -> dict[int, dict]:
    response = client.get("/api/episodes")
    assert response.status_code == 200, response.text
    return {e["episode"]: e for e in response.json()}


def analyze(client, episode: dict, **body) -> None:
    response = client.post(f"/api/episodes/{episode['id']}/ingest", json=body)
    assert response.status_code == 202, response.text
    assert services(client).jobs.wait_idle()


def glossed(media: Path, number: int = 1) -> Path:
    return media / "Show" / f"Show.S01E0{number}.Glossed.es.srt"


def units_of(client, episode_id: str) -> dict[str, dict]:
    view = client.get(f"/api/episodes/{episode_id}/view").json()
    return {u["surface"]: u for cue in view["cues"] for u in cue["units"]}


# episodes, ingest, view


def test_ingest_writes_the_glossed_file_beside_the_video(client, media, runner):
    first = listing(client)[1]
    assert first == {
        "id": first["id"], "title": "Episode 1", "series": "Show", "season": 1, "episode": 1,
        "status": "new", "error": None, "progress": None, "watched": False, "translated": False,
        "viewable": False,
    }
    response = client.post(f"/api/episodes/{first['id']}/ingest")  # no body
    assert response.json() == {"status": "queued"}
    assert services(client).jobs.wait_idle()

    done = listing(client)[1]
    assert (done["status"], done["translated"], done["viewable"], done["error"]) == ("ready", True, True, None)
    text = glossed(media).read_text(encoding="utf-8")
    assert "paquete [package]" in text and "Vendrán [will come; VENIR]" in text
    assert glossed(media).stat().st_mode & 0o044 == 0o044  # the media server can read it
    assert not list(media.rglob("*.tmp"))
    request = runner.requests[0]
    assert request.video_path.endswith("Show.S01E01.mkv") and request.provider == "auto"
    assert request.episode.id == first["id"]


def test_view_joins_bundle_choices_and_learner(client):
    episode = listing(client)[1]
    assert client.get(f"/api/episodes/{episode['id']}/view").status_code == 404
    analyze(client, episode)
    view = client.get(f"/api/episodes/{episode['id']}/view").json()
    assert view["episode"]["id"] == episode["id"] and view["episode"]["status"] == "ready"
    assert view["analysis"]["provider"] == "test"
    assert view["forecast"]["glosses"] == 3 and view["forecast"]["text"]
    assert [c["es"] for c in view["cues"]] == LINES and view["cues"][0]["en"] == "English 1"
    units = units_of(client, episode["id"])
    assert units["paquete"]["glossed"] and units["paquete"]["shown_gloss"] == "package"
    assert units["Vendrán"]["infinitive"] == "VENIR"
    assert not units["el"]["glossed"] and units["el"]["shown_gloss"] == ""
    assert units["paquete"]["p_known"] < 0.5 < units["el"]["p_known"]


def test_ready_episodes_are_not_analyzed_again_without_force(client, runner):
    episode = listing(client)[1]
    analyze(client, episode)
    assert client.post(f"/api/episodes/{episode['id']}/ingest", json={}).json() == {"status": "ready"}
    analyze(client, episode, force=True)
    assert len(runner.requests) == 2


def test_word_sheet(client):
    episode = listing(client)[1]
    analyze(client, episode)
    units = units_of(client, episode["id"])
    word = client.get("/api/word", params={"episode_id": episode["id"], "unit_id": units["paquete"]["id"]})
    assert word.json() == {
        "surface": "paquete", "lemma": "paquete", "pos": "NOUN", "dictionary_form": "paquete",
        "verb_form": "", "gloss": "package", "p_known": units["paquete"]["p_known"], "status": "learning",
        "senses": [{"gloss": "package", "tags": []}, {"gloss": "packet", "tags": ["Spain"]}],
    }
    verb = client.get("/api/word", params={"episode_id": episode["id"], "unit_id": units["Vendrán"]["id"]})
    assert verb.json()["verb_form"] == "future, 3rd person plural (ellos, ustedes)"
    missing = client.get("/api/word", params={"episode_id": episode["id"], "unit_id": "9:9-10"})
    assert missing.status_code == 404


@pytest.mark.parametrize(
    "morph, expected",
    [
        (Morph(verb_form="Fin", mood="Ind", tense="Past", person=2, number="Plur"),
         "preterite, 2nd person plural (vosotros)"),
        (Morph(verb_form="Fin", mood="Sub", tense="Imp", person=1, number="Sing"),
         "imperfect subjunctive, 1st person singular (yo)"),
        (Morph(verb_form="Fin", mood="Cnd", person=3, number="Sing"),
         "conditional, 3rd person singular (él, ella, usted)"),
        (Morph(verb_form="Ger"), "gerund"),
        (Morph(), ""),
    ],
)
def test_describe_verb(morph, expected):
    unit = Unit(id="1:0-1", cue_id=1, token_start=0, token_end=1, surface="x", key="x|VERB", lemma="x",
                pos="VERB", dictionary_form="x", morph=morph)
    assert describe_verb(unit) == expected


# the learner loop and re-rendering


def test_a_stop_tap_rerenders_the_glossed_file(client, media):
    episode = listing(client)[1]
    analyze(client, episode)
    unit = units_of(client, episode["id"])["paquete"]
    tap = {"episode_id": episode["id"], "unit_id": unit["id"], "action": "stop"}
    assert client.post("/api/taps", json=tap).status_code == 204
    after = units_of(client, episode["id"])
    assert not after["paquete"]["glossed"] and after["esquina"]["glossed"]  # the cached view is dropped
    services(client).rerender.flush()
    text = glossed(media).read_text(encoding="utf-8")
    assert "[package]" not in text and "[corner]" in text


def test_a_knew_tap_waits_for_another_reason_to_rerender(client, media):
    episode = listing(client)[1]
    analyze(client, episode)
    unit = units_of(client, episode["id"])["paquete"]
    glossed(media).unlink()
    client.post("/api/taps", json={"episode_id": episode["id"], "unit_id": unit["id"], "action": "knew"})
    services(client).rerender.flush()
    assert not glossed(media).exists()


def test_only_level_and_help_changes_rerender(client, media):
    episode = listing(client)[1]
    analyze(client, episode)
    glossed(media).unlink()
    settings = client.put("/api/settings", json={"offset_ms": 500, "english_mode": "tap"}).json()
    assert (settings["offset_ms"], settings["english_mode"], settings["level"]) == (500, "tap", "A2")
    services(client).rerender.flush()
    assert not glossed(media).exists()
    assert client.put("/api/settings", json={"help": "more"}).json()["help"] == "more"
    services(client).rerender.flush()
    assert glossed(media).exists()
    assert client.get("/api/settings").json()["offset_ms"] == 500


@pytest.mark.parametrize("body", [{"level": "C1"}, {"colour": "red"}, {"offset_ms": "soon"}])
def test_bad_settings_are_refused_with_a_readable_detail(client, body):
    response = client.put("/api/settings", json=body)
    assert response.status_code == 422 and isinstance(response.json()["detail"], str)


def test_quiz_flow(client, media):
    episode = listing(client)[1]
    analyze(client, episode)
    quiz = client.get(f"/api/quiz/{episode['id']}", params={"kind": "post"}).json()
    assert quiz["kind"] == "post" and quiz["items"]
    assert all("answer" not in item for item in quiz["items"])
    exported = client.get("/api/export").json()
    assert exported["quizzes"] and exported["contexts"]

    glossed(media).unlink()
    answers = [{"item_id": i["item_id"], "choice": 0} for i in quiz["items"]]
    result = client.post(f"/api/quiz/{quiz['quiz_id']}/answers", json={"answers": answers}).json()
    assert {"score", "total", "moved", "theta_before", "theta_after", "results"} <= result.keys()
    services(client).rerender.flush()
    assert glossed(media).exists()

    assert client.post("/api/quiz/nope/answers", json={"answers": []}).status_code == 404
    bad = client.get(f"/api/quiz/{episode['id']}").json()
    wrong = {"answers": [{"item_id": bad["items"][0]["item_id"], "choice": 99}]}
    assert client.post(f"/api/quiz/{bad['quiz_id']}/answers", json=wrong).status_code == 422
    assert client.get(f"/api/quiz/{episode['id']}", params={"kind": "final"}).status_code == 422


def test_opening_the_post_quiz_records_exposures_once(client):
    episode = listing(client)[1]
    analyze(client, episode)
    client.get(f"/api/quiz/{episode['id']}", params={"kind": "warmup"})
    assert client.get("/api/export").json()["exposures"] == []
    client.get(f"/api/quiz/{episode['id']}", params={"kind": "post"})
    client.get(f"/api/quiz/{episode['id']}", params={"kind": "post"})
    exposures = client.get("/api/export").json()["exposures"]
    assert sorted(e["key"] for e in exposures) == ["esquina|NOUN", "paquete|NOUN", "venir|VERB"]


def test_placement(client):
    quiz = client.get("/api/placement").json()
    assert quiz["kind"] == "placement" and len(quiz["items"]) >= 8
    answers = [{"item_id": i["item_id"], "choice": None} for i in quiz["items"]]
    result = client.post(f"/api/quiz/{quiz['quiz_id']}/answers", json={"answers": answers}).json()
    assert result["score"] == 0 and result["theta_after"] > result["theta_before"]


# ids, origins, static files, health


@pytest.mark.parametrize("bad", ["nope", "..", "%2e%2e", "a%2F..%2Fb", "x" * 200])
def test_only_ids_the_library_knows(client, bad):
    assert client.get(f"/api/episodes/{bad}/view").status_code == 404
    assert client.post(f"/api/episodes/{bad}/ingest").status_code in (404, 405)
    assert client.get(f"/api/quiz/{bad}").status_code == 404
    tap = {"episode_id": bad, "unit_id": "1:0-1", "action": "stop"}
    assert client.post("/api/taps", json=tap).status_code == 404


def test_requests_from_other_sites_are_refused(client):
    for origin in ("http://evil.example", "null", "http://testserver:81"):
        response = client.put("/api/settings", json={"help": "less"}, headers={"Origin": origin})
        assert response.status_code == 403 and response.json()["detail"]
    assert client.get("/api/settings").json()["help"] == "default"
    same = client.put("/api/settings", json={"help": "less"}, headers={"Origin": "http://testserver"})
    assert same.status_code == 200
    assert client.get("/api/settings", headers={"Origin": "http://evil.example"}).status_code == 200


@pytest.mark.parametrize("host", [
    "192.168.1.20:8080", "[::1]:8080", "[fd00::7]", "localhost:8080", "nas", "Media.Local.", "box.lan:80",
    "tv.home.arpa", "spanglisher.internal", "TV.example.com:443",
])
def test_names_of_the_home_network_are_accepted(tmp_path, media, runner, host):
    config = Config(data_dir=tmp_path / "data", media_dir=media, hosts=("tv.example.com",))
    with TestClient(make_app(tmp_path, runner, config)) as client:
        assert client.get("/api/episodes", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("host", [
    "evil.example.com", "evil.example.com:8080", "localhost.evil.com", "127.0.0.1.nip.io",
    "media.local.evil.com", "::1", "[evil.com]", "evil.com:port", "",
])
def test_a_domain_pointed_at_the_server_is_refused(client, host):
    headers = {"Host": host, "Origin": f"http://{host}"}  # what a rebound page sends
    for response in (
        client.get("/api/export", headers=headers),
        client.get("/", headers=headers),
        client.put("/api/settings", json={"help": "less"}, headers=headers),
    ):
        assert response.status_code == 403 and "SPANGLISHER_HOSTS" in response.json()["detail"]
    assert client.get("/api/settings").json()["help"] == "default"


def test_extra_host_names_come_from_the_environment():
    env = {"SPANGLISHER_HOSTS": " TV.example.com:8080, https://other.example.org/ ,,"}
    assert Config.from_env(env).hosts == ("tv.example.com", "other.example.org")
    assert Config.from_env({"SPANGLISHER_HOSTS": ""}).hosts == ()


def test_missing_web_client_gets_a_helpful_page(client):
    page = client.get("/")
    assert page.status_code == 200 and "has not been built" in page.text
    assert client.get("/api/nothing").status_code == 404
    assert client.get("/api/nothing").json()["detail"]


def test_web_client_files(tmp_path, media, runner):
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<title>app</title>")
    (web / "app.js").write_text("//js")
    (tmp_path / "secret.txt").write_text("secret")
    with TestClient(make_app(tmp_path, runner, web_dir=web)) as client:
        for path in ("/", "/index.html", "/some/route"):
            response = client.get(path)
            assert "app" in response.text and response.headers["cache-control"] == "no-cache"
        assert client.get("/app.js").text == "//js"
        assert client.get("/missing.js").status_code == 404
        for path in ("/%2e%2e/secret.txt", "/..%2Fsecret.txt", "/%00.js"):
            assert "secret" not in client.get(path).text


def test_health(client):
    health = client.get("/api/health").json()
    assert health["ok"] is True and health["lexicon"] is True
    assert health["codex"] == {"available": False, "reason": "not logged in"}
    assert health["jellyfin"]["configured"] is False and health["jellyfin"]["connected"] is False


def test_without_a_lexicon_the_service_says_so(tmp_path, media):
    app = create_app(Config(data_dir=tmp_path / "data", media_dir=media, provider="dictionary"))
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert (health["ok"], health["lexicon"]) == (False, False)
        assert health["codex"] == {"available": False, "reason": "SPANGLISHER_PROVIDER is set to dictionary"}
        assert [e["status"] for e in client.get("/api/episodes").json()] == ["new", "new"]
        assert client.get("/api/settings").status_code == 200  # they do not need it
        placement = client.get("/api/placement")
        assert placement.status_code == 503 and "build-lexicon" in placement.json()["detail"]


def test_the_service_runs_without_importing_spacy(tmp_path):
    code = (
        "import sys; from pathlib import Path; from spanglisher.config import Config; "
        "from spanglisher.service import create_app; "
        f"create_app(Config(data_dir=Path({str(tmp_path)!r}))); "
        # what a quiz loads later
        "import spanglisher.quiz, spanglisher.inflect, spanglisher.pipeline; from lemminflect import getInflection; "
        "print(getInflection('come', 'VBD')[0], 'spacy' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True)
    assert done.stdout.strip() == "came False"


# the job queue


def test_rate_limit_waits_and_resumes(tmp_path, media, runner):
    runner.failures = [LLMRateLimited("You've hit your usage limit")]
    with TestClient(make_app(tmp_path, runner, retry_s=(0.4, 0.4))) as client:
        episodes = listing(client)
        client.post(f"/api/episodes/{episodes[1]['id']}/ingest")
        waiting = wait_for(lambda: (e := listing(client)[1])["error"] and e)
        assert waiting["status"] == "queued" and "usage limit" in waiting["error"]
        client.post(f"/api/episodes/{episodes[2]['id']}/ingest")
        assert len(runner.requests) == 1  # nothing else starts while the limit lasts
        wait_for(lambda: all(e["status"] == "ready" for e in listing(client).values()))
        assert listing(client)[1]["error"] is None
        assert [r.episode.episode for r in runner.requests] == [1, 1, 2]
        assert runner.requests[0].cache_dir == runner.requests[1].cache_dir  # finished windows are reused


def test_a_reset_on_another_day_is_waited_for_across_restarts(tmp_path, media, monkeypatch):
    ahead = [0.0]
    clock = types.SimpleNamespace(time=lambda: time.time() + ahead[0], monotonic=time.monotonic)
    monkeypatch.setattr(jobs_module, "time", clock)
    monkeypatch.setattr(jobs_module, "POLL_S", 0.05)
    reset = datetime.now() + timedelta(days=3)
    message = ("You've hit your usage limit. Upgrade to Pro or try again at "
               f"{reset:%b} {reset.day}th, {reset.year} {reset:%I:%M %p}.")
    events = json.dumps({"type": "turn.failed", "error": {"message": message}})
    with pytest.raises(LLMRateLimited) as limited:
        llm._read_result(1, events, "", "")

    first, later = FakeRunner(), FakeRunner()
    first.failures = [limited.value]
    with TestClient(make_app(tmp_path, first)) as client:
        episode = listing(client)[1]
        client.post(f"/api/episodes/{episode['id']}/ingest")
        job = wait_for(lambda: (j := services(client).jobs.state(episode["id"])).error and j)
        assert job.status == "queued" and job.attempts == 0  # not one of the blind tries
        assert 2.9 * 86400 < job.not_before - time.time() <= 3 * 86400
        assert f"{reset:%d %b}" in job.error
    with TestClient(make_app(tmp_path, later)) as client:
        client.post(f"/api/episodes/{listing(client)[2]['id']}/ingest")
        ahead[0] = 7 * 3600  # past the cap for guessed waits
        time.sleep(0.3)
        assert not later.requests
        ahead[0] = 3 * 86400 + 60  # the worker notices without being woken
        wait_for(lambda: all(e["status"] == "ready" for e in listing(client).values()))


def test_a_failed_reanalysis_leaves_the_old_bundle_in_use(tmp_path, media):
    class Gated(FakeRunner):
        def __init__(self):
            super().__init__()
            self.gate = threading.Event()
            self.gate.set()

        def __call__(self, request, progress):
            self.gate.wait(10)
            return super().__call__(request, progress)

    runner = Gated()
    with TestClient(make_app(tmp_path, runner)) as client:
        episode = listing(client)[1]
        analyze(client, episode)
        glossed(media).unlink()
        runner.gate.clear()
        runner.failures = [LLMError("no good")]
        client.post(f"/api/episodes/{episode['id']}/ingest", json={"force": True})
        wait_for(lambda: listing(client)[1]["status"] == "analyzing")
        client.put("/api/settings", json={"help": "more"})
        services(client).rerender.flush()
        assert not glossed(media).exists()  # left to the analysis
        runner.gate.set()
        wait_for(lambda: listing(client)[1]["status"] == "error")
        client.put("/api/settings", json={"help": "less"})
        services(client).rerender.flush()
        assert glossed(media).exists()


def outage(completed: int = 0, total: int = 6) -> LLMUnavailable:
    error = LLMUnavailable("codex failed on 2 windows in a row")
    error.completed_windows, error.windows_total = [{}] * completed, total
    return error


def test_an_unavailable_llm_is_retried_then_given_up(tmp_path, media, runner):
    runner.failures = [outage(2), outage(2), outage(2), outage(2), outage(2), outage(2)]
    with TestClient(make_app(tmp_path, runner, outage_retry_s=(0.02, 0.05))) as client:
        episode = listing(client)[1]
        client.post(f"/api/episodes/{episode['id']}/ingest")
        failed = wait_for(lambda: (e := listing(client)[1])["status"] == "error" and e)
        # the first try got 2 windows done; the next 5 got no further
        assert len(runner.requests) == 6
        assert "5 tries without progress" in failed["error"] and "2 of 6 parts" in failed["error"]
        caches = {r.cache_dir for r in runner.requests}
        assert len(caches) == 1 and Path(caches.pop()).is_relative_to(tmp_path / "data")
        analyze(client, episode, force=True)  # by hand
        assert listing(client)[1]["status"] == "ready"


def test_progress_keeps_an_unavailable_job_alive(tmp_path, media, runner):
    runner.failures = [outage(done, total=20) for done in range(1, 9)]
    with TestClient(make_app(tmp_path, runner, outage_retry_s=(0.01, 0.02))) as client:
        episode = listing(client)[1]
        client.post(f"/api/episodes/{episode['id']}/ingest")
        wait_for(lambda: listing(client)[1]["status"] == "ready")
        assert len(runner.requests) == 9
        job = services(client).jobs.state(episode["id"])
        assert (job.outages, job.stalls, job.completed) == (0, 0, 0)


def test_the_wait_for_an_unavailable_llm_starts_at_two_minutes(client, runner):
    runner.failures = [outage()]
    episode = listing(client)[1]
    client.post(f"/api/episodes/{episode['id']}/ingest")
    job = wait_for(lambda: (j := services(client).jobs.state(episode["id"])).outages and j)
    assert job.status == "queued" and "not answering" in job.error
    assert 100 < job.not_before - time.time() <= 120


@pytest.mark.parametrize("failed, warned", [(3, True), (2, False), (0, False)])
def test_every_window_failing_is_a_warning(tmp_path, monkeypatch, failed, warned):
    def fake(cues, info, lexicon, provider, **options):
        bundle = make_bundle(info, translated=False)
        bundle.analysis.windows_total, bundle.analysis.windows_failed = 3, failed
        return bundle

    stub_modules(monkeypatch, Provider(), fake)
    warnings = run_analysis(request_for(tmp_path), lambda *_: None).analysis.warnings
    assert any("every part" in w for w in warnings) is warned


@pytest.mark.parametrize("total, failed, kept", [(3, 0, False), (3, 1, True), (0, 0, True)])
def test_finished_windows_are_kept_until_the_llm_did_them_all(tmp_path, media, total, failed, kept):
    class Caching(FakeRunner):
        def __call__(self, request, progress):
            touch(Path(request.cache_dir) / "window-1.json")
            bundle = super().__call__(request, progress)
            bundle.analysis.windows_total, bundle.analysis.windows_failed = total, failed
            return bundle

    runner = Caching()
    with TestClient(make_app(tmp_path, runner)) as client:
        analyze(client, listing(client)[1])
    assert Path(runner.requests[0].cache_dir).exists() is kept


def test_not_logged_in_is_an_error_with_instructions(client, runner):
    runner.failures = [AnalysisFailed("not_logged_in", f"Codex is not logged in. {llm.LOGIN_HINT}")]
    episode = listing(client)[1]
    analyze(client, episode)
    failed = listing(client)[1]
    assert failed["status"] == "error" and "Sign in under Settings in the web app" in failed["error"]
    assert "codex login --device-auth" in failed["error"] and "analyze the episode again" in failed["error"]
    analyze(client, episode, force=True)
    assert listing(client)[1]["status"] == "ready"


def test_a_missing_video_says_where_it_was_looked_for(tmp_path, runner, media):
    with TestClient(make_app(tmp_path, runner)) as client:
        episode = listing(client)[1]
        services(client).library.episodes()  # cached
        (media / "Show" / "Show.S01E01.mkv").unlink()
        analyze(client, episode)
        failed = services(client).jobs.state(episode["id"])
        assert failed.status == "error" and "SPANGLISHER_PATH_MAP" in failed.error and not runner.requests


def test_an_interrupted_analysis_resumes_after_a_restart(tmp_path, media, runner):
    with TestClient(make_app(tmp_path, runner)) as client:
        ids = {n: e["id"] for n, e in listing(client).items()}
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    stored = {
        ids[1]: {"status": "analyzing", "queued_at": 1, "progress": 0.5},
        ids[2]: {"status": "analyzing", "queued_at": 2, "interrupted": 2},
    }
    (data / "jobs.json").write_text(json.dumps({"jobs": stored}))
    with TestClient(make_app(tmp_path, runner)) as client:
        assert services(client).jobs.wait_idle()
        episodes = listing(client)
        assert episodes[1]["status"] == "ready" and len(runner.requests) == 1
        assert episodes[2]["status"] == "error" and "interrupted" not in episodes[1].values()
    saved = json.loads((data / "jobs.json").read_text())["jobs"]
    assert saved[ids[1]]["status"] == "ready"


def test_corrupt_job_file_does_not_stop_the_service(tmp_path, media, runner):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "jobs.json").write_text("{not json")
    with TestClient(make_app(tmp_path, runner)) as client:
        assert listing(client)[1]["status"] == "new"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_read_only_folder_gets_the_file_in_the_data_folder(client, media):
    episode = listing(client)[1]
    (media / "Show").chmod(0o555)
    try:
        analyze(client, episode)
    finally:
        (media / "Show").chmod(0o755)
    fallback = services(client).config.out_dir / episode["id"] / glossed(media).name
    assert "[package]" in fallback.read_text(encoding="utf-8") and not glossed(media).exists()
    view = client.get(f"/api/episodes/{episode['id']}/view").json()
    assert any("not beside the video" in w for w in view["analysis"]["warnings"])
    assert listing(client)[1]["status"] == "ready"


def test_an_unreadable_file_name_is_an_error_not_a_crash(tmp_path, runner):
    media = tmp_path / "media"
    touch(media / os.fsdecode(b"Canci\xf3n.mkv"))
    with TestClient(make_app(tmp_path, runner)) as client:
        [episode] = client.get("/api/episodes").json()
        analyze(client, episode)
        [failed] = client.get("/api/episodes").json()
        assert failed["status"] == "error" and "UTF-8" in failed["error"] and not runner.requests


def test_stopping_reaches_a_child_that_was_still_starting(tmp_path, media):
    class LateStarter:
        entered, stopped = threading.Event(), threading.Event()
        started = False

        def __call__(self, request, progress):
            self.entered.set()
            time.sleep(0.3)
            self.started = True
            self.stopped.wait(20)
            raise AnalysisFailed("crash", "stopped")

        def stop(self):
            if self.started:
                self.stopped.set()

    runner = LateStarter()
    with TestClient(make_app(tmp_path, runner)) as client:
        episode = listing(client)[1]
        client.post(f"/api/episodes/{episode['id']}/ingest")
        assert runner.entered.wait(5)
        closing = time.monotonic()
    assert time.monotonic() - closing < 5
    saved = json.loads((tmp_path / "data" / "jobs.json").read_text())["jobs"]
    assert saved[episode["id"]]["status"] == "queued"  # it will run at the next start


def test_the_glossary_grows_per_series(client, runner):
    episodes = listing(client)
    analyze(client, episodes[1])
    path = Path(runner.requests[0].glossary_path)
    assert path.parent == services(client).config.glossary_dir and path.is_file()
    analyze(client, episodes[2])
    assert runner.requests[1].glossary_path == str(path)


def test_debouncer_runs_once_after_a_burst():
    calls = []
    debouncer = Debouncer(lambda: calls.append(1), delay_s=0.05, max_wait_s=1)
    for _ in range(5):
        debouncer.request()
    wait_for(lambda: calls)
    time.sleep(0.1)
    debouncer.flush()
    assert calls == [1]
    debouncer.close()
    debouncer.request()
    debouncer.flush()
    assert calls == [1]


def test_closing_waits_for_a_rerender_in_progress():
    done = []

    def action():
        time.sleep(0.3)
        done.append(1)

    debouncer = Debouncer(action, delay_s=0)
    debouncer.request()
    time.sleep(0.1)
    debouncer.close()
    assert done == [1]


def test_debouncer_does_not_wait_forever_during_a_long_burst():
    calls = []
    debouncer = Debouncer(lambda: calls.append(1), delay_s=0.2, max_wait_s=0.3)
    started = time.monotonic()
    while not calls and time.monotonic() - started < 3:
        debouncer.request()
        time.sleep(0.05)
    assert calls and time.monotonic() - started < 1.5
    debouncer.close()


# with Jellyfin


@pytest.fixture
def jellyfin(tmp_path):
    items = [
        make_item(f"/jelly/Show/Show.S01E0{n}.mkv", f"Part {n}", series="Show", season=1, episode=n)
        for n in (1, 2, 3)
    ]
    for n in (1, 2, 3):
        touch(tmp_path / "media" / "Show" / f"Show.S01E0{n}.mkv")
    outside = touch(tmp_path / "other" / "Film.mkv")
    items.append(make_item(str(outside), "Film"))
    return FakeJellyfin(items)


@pytest.fixture
def tv(tmp_path, jellyfin, runner):
    """The app following a fake Jellyfin."""
    with serve(jellyfin.app) as url:
        config = Config(
            data_dir=tmp_path / "data", jellyfin_url=url, jellyfin_api_key="test-key",
            path_map=parse_path_map(f"/jelly={tmp_path / 'media'}"),
        )
        with TestClient(make_app(tmp_path, runner, config=config)) as client:
            services(client).library.cache_seconds = 0
            services(client).monitor.min_interval_s = 0
            yield client


def ids_of(jellyfin):
    return {item["IndexNumber"]: item["Id"] for item in jellyfin.items}


def test_new_subtitle_asks_jellyfin_to_refresh(tv, jellyfin, tmp_path):
    analyze(tv, listing(tv)[1])
    assert jellyfin.refreshed == [ids_of(jellyfin)[1]]
    assert glossed(tmp_path / "media").is_file()


def test_a_video_outside_the_media_folders_is_not_written_beside(tv, jellyfin, tmp_path):
    film = next(e for e in tv.get("/api/episodes").json() if e["title"] == "Film")
    analyze(tv, film)
    assert not (tmp_path / "other" / "Film.Glossed.es.srt").exists() and jellyfin.refreshed == []
    assert (services(tv).config.out_dir / film["id"] / "Film.Glossed.es.srt").is_file()
    warnings = tv.get(f"/api/episodes/{film['id']}/view").json()["analysis"]["warnings"]
    assert any("SPANGLISHER_PATH_MAP" in w for w in warnings)


def test_rerender_skips_watched_and_playing_episodes(tv, jellyfin, tmp_path):
    episodes = listing(tv)
    for n in (1, 2, 3):
        analyze(tv, episodes[n])
    media = tmp_path / "media"
    for n in (1, 2, 3):
        glossed(media, n).unlink()
    jellyfin.played.add(("ana", ids_of(jellyfin)[1]))
    jellyfin.play(ids_of(jellyfin)[2], user="luis")
    tv.put("/api/settings", json={"level": "A1"})
    services(tv).rerender.flush()
    assert [glossed(media, n).exists() for n in (1, 2, 3)] == [False, False, True]


def test_watched_episodes_count_as_exposures(tv, jellyfin):
    analyze(tv, listing(tv)[1])
    assert tv.get("/api/export").json()["exposures"] == []
    jellyfin.played.add(("ana", ids_of(jellyfin)[1]))
    jellyfin.played.add(("ana", ids_of(jellyfin)[2]))  # never analyzed: nothing to record
    assert listing(tv)[1]["watched"]
    listing(tv)
    exposures = tv.get("/api/export").json()["exposures"]
    assert {e["episode_id"] for e in exposures} == {ids_of(jellyfin)[1]} and len(exposures) == 3


def test_playback_follows_the_tv_and_controls_it(tv, jellyfin):
    idle = tv.get("/api/playback").json()
    assert (idle["connected"], idle["episode_id"], idle["position_ms"]) == (False, None, None)
    assert idle["reason"] == "Nothing is playing" and idle["server_time_ms"] > 0
    assert tv.post("/api/playback/command", json={"command": "pause"}).status_code == 409

    player = jellyfin.play(ids_of(jellyfin)[2], position_s=60)
    now = tv.get("/api/playback").json()
    assert now["connected"] and now["episode_id"] == ids_of(jellyfin)[2] and now["title"] == "Part 2"
    assert (now["session_id"], now["device"], now["can_control"], now["paused"]) == (
        "tv1", "Living room TV", True, False)
    assert 60_000 <= now["position_ms"] < 62_000

    assert tv.post("/api/playback/command", json={"command": "pause"}).status_code == 204
    assert player.paused and tv.get("/api/playback").json()["paused"]
    assert tv.post("/api/playback/command", json={"command": "seek", "position_ms": 90_000}).status_code == 204
    assert jellyfin.commands[-1] == ("tv1", "Seek", 900_000_000)
    assert tv.get("/api/playback").json()["position_ms"] == 90_000
    assert tv.post("/api/playback/command", json={"command": "seek"}).status_code == 409
    assert tv.post("/api/playback/command", json={"command": "play"}).status_code == 204
    assert not player.paused

    player.remote = False
    refused = tv.post("/api/playback/command", json={"command": "pause"})
    assert refused.status_code == 409 and "remote control" in refused.json()["detail"]
    assert tv.post("/api/playback/command", json={"command": "stop"}).status_code == 422


def test_playing_something_outside_the_library(tv, jellyfin):
    jellyfin.play(fake_id("trailer"))
    state = tv.get("/api/playback").json()
    assert state["connected"] and state["episode_id"] is None and "not in the library" in state["reason"]


def test_jellyfin_health_and_outage(tv, jellyfin):
    assert tv.get("/api/health").json()["jellyfin"] == {"configured": True, "connected": True, "reason": None}
    services(tv).library.cache_seconds = 30
    listing(tv)
    jellyfin.fail_status = 503
    services(tv).library.cache_seconds = 0
    assert len(listing(tv)) == 4  # the last known list
    services(tv).monitor.max_silence_s = 0
    assert "503" in tv.get("/api/playback").json()["reason"]


def test_without_jellyfin_there_is_no_playback(client):
    state = client.get("/api/playback").json()
    assert state["connected"] is False and "not configured" in state["reason"]
    assert client.post("/api/playback/command", json={"command": "play"}).status_code == 409


# the analysis itself and the child process


class Provider:
    def __init__(self, ready=True, name="codex", installed=True):
        self.ready, self.name, self._installed = ready, name, installed

    def installed(self):
        return self._installed

    def available(self):
        return (True, "") if self.ready else (False, f"{self.name.title()} is not logged in.")


def stub_modules(monkeypatch, provider, analyze, claude=None):
    llm = types.ModuleType("spanglisher.llm")
    llm.CodexProvider = lambda: provider
    llm.ClaudeProvider = lambda: claude or Provider(False, "claude", installed=False)
    pipeline = types.ModuleType("spanglisher.pipeline")
    pipeline.analyze_episode = analyze
    lexicon = types.ModuleType("spanglisher.lexicon")
    lexicon.Lexicon = StubLexicon
    for stub in (llm, pipeline, lexicon):
        monkeypatch.setitem(sys.modules, stub.__name__, stub)


def request_for(tmp_path, **changes) -> AnalysisRequest:
    subtitle = tmp_path / "ep.es.srt"
    subtitle.write_text("1\n00:00:01,000 --> 00:00:02,000\nDeja el paquete.\n", encoding="utf-8")
    values = {
        "episode": EpisodeInfo(id="e1", title="One"), "subtitle_path": str(subtitle), "lexicon_path": "unused",
        "work_dir": str(tmp_path / "work"), "cache_dir": str(tmp_path / "cache"),
        "output_path": str(tmp_path / "work" / "jobs" / "e1.bundle.json"),
    }
    return AnalysisRequest(**{**values, **changes})


@pytest.mark.parametrize("ready, expected", [(True, "codex"), (False, None)])
def test_auto_provider_falls_back_to_the_dictionary(tmp_path, monkeypatch, ready, expected):
    used = []

    def fake(cues, info, lexicon, provider, **options):
        used.append(provider and provider.name)
        assert [c.text for c in cues] == ["Deja el paquete."] and options["cache_dir"]
        return make_bundle(info)

    stub_modules(monkeypatch, Provider(ready), fake)
    bundle = run_analysis(request_for(tmp_path), lambda *_: None)
    assert used == [expected]
    assert bool(bundle.analysis.warnings) is not ready


def test_codex_provider_requires_a_login(tmp_path, monkeypatch):
    stub_modules(monkeypatch, Provider(False), lambda *a, **k: pytest.fail("must not analyze"))
    with pytest.raises(AnalysisFailed) as failure:
        run_analysis(request_for(tmp_path, provider="codex"), lambda *_: None)
    assert failure.value.kind == "not_logged_in"


@pytest.mark.parametrize("provider, done, falls_back", [("auto", [], True), ("auto", [1], False),
                                                        ("codex", [], False)])
def test_a_rejected_login_at_the_start(tmp_path, monkeypatch, provider, done, falls_back):
    def fake(cues, info, lexicon, chosen, **options):
        if chosen:
            error = LLMNotLoggedIn("token expired")
            error.completed_windows = done
            raise error
        return make_bundle(info, translated=False)

    stub_modules(monkeypatch, Provider(), fake)
    request = request_for(tmp_path, provider=provider)
    if falls_back:
        assert any("rejected" in w for w in run_analysis(request, lambda *_: None).analysis.warnings)
    else:
        with pytest.raises(LLMNotLoggedIn):
            run_analysis(request, lambda *_: None)


@pytest.mark.parametrize("codex, claude, expected", [(True, True, "codex"), (False, True, "claude"),
                                                     (False, False, None)])
def test_auto_prefers_codex_then_claude(tmp_path, monkeypatch, codex, claude, expected):
    used = []

    def fake(cues, info, lexicon, chosen, **options):
        used.append(chosen and chosen.name)
        return make_bundle(info)

    stub_modules(monkeypatch, Provider(codex), fake, claude=Provider(claude, "claude"))
    warnings = run_analysis(request_for(tmp_path), lambda *_: None).analysis.warnings
    assert used == [expected]
    assert [w for w in warnings if "Claude is not logged in" in w] == ([] if expected else warnings)


def test_a_chosen_claude_that_is_not_logged_in_fails_the_job(tmp_path, monkeypatch):
    stub_modules(monkeypatch, Provider(), lambda *a, **k: pytest.fail("must not analyze"),
                 claude=Provider(False, "claude"))
    with pytest.raises(AnalysisFailed, match="Claude is not logged in") as failure:
        run_analysis(request_for(tmp_path, provider="claude"), lambda *_: None)
    assert failure.value.kind == "not_logged_in"


def test_a_rejected_codex_login_hands_over_to_claude(tmp_path, monkeypatch):
    used = []

    def fake(cues, info, lexicon, chosen, **options):
        used.append(chosen.name)
        if chosen.name == "codex":
            raise LLMNotLoggedIn("token expired")
        return make_bundle(info)

    stub_modules(monkeypatch, Provider(), fake, claude=Provider(name="claude"))
    warnings = run_analysis(request_for(tmp_path), lambda *_: None).analysis.warnings
    assert used == ["codex", "claude"] and any("Claude is used instead" in w for w in warnings)


CHILD = """
import sys, types
from pathlib import Path
import spanglisher.llm
from spanglisher.models import AnalysisInfo, Bundle, BundleCue

def analyze_episode(cues, info, lexicon, provider, *, progress, **options):
    if info.title == "limited":
        raise spanglisher.llm.LLMRateLimited("usage limit", reset_hint="in 2 hours")
    if info.title == "dated":
        from datetime import datetime, timedelta
        reset = datetime.now() + timedelta(days=2)
        hint = f"at {reset:%b} {reset.day}th, {reset.year} {reset:%I:%M %p}"
        raise spanglisher.llm.LLMRateLimited("usage limit", reset_hint=hint)
    if info.title == "outage":
        error = spanglisher.llm.LLMUnavailable("no answer")
        error.completed_windows, error.windows_total = [{}, {}], 5
        raise error
    if info.title == "killed":
        import os, signal
        os.kill(os.getpid(), signal.SIGKILL)
    if info.title == "broken":
        raise SystemExit(3)
    print("a library prints to stdout")
    progress(1, 2)
    progress(2, 2)
    lines = [BundleCue(id=c.id, start_ms=c.start_ms, end_ms=c.end_ms, es=c.text) for c in cues]
    return Bundle(episode=info, analysis=AnalysisInfo(provider="dictionary", created_at="now"),
                  cues=lines, units=[])

pipeline = types.ModuleType("spanglisher.pipeline")
pipeline.analyze_episode = analyze_episode
lexicon = types.ModuleType("spanglisher.lexicon")
lexicon.Lexicon = lambda path: None
sys.modules.update({"spanglisher.pipeline": pipeline, "spanglisher.lexicon": lexicon})
from spanglisher.jobs import analyze_child
sys.exit(analyze_child(Path(sys.argv[1])))
"""


def run_child(tmp_path, title):
    runner = SubprocessRunner([sys.executable, "-c", CHILD], timeout_s=30)
    seen = []
    request = request_for(tmp_path, provider="dictionary", episode=EpisodeInfo(id="e1", title=title))
    return runner(request, lambda done, total: seen.append((done, total))), seen


def test_subprocess_runner_returns_the_bundle_and_progress(tmp_path):
    bundle, seen = run_child(tmp_path, "fine")
    assert [c.es for c in bundle.cues] == ["Deja el paquete."] and seen == [(1, 2), (2, 2)]
    assert "a library prints" in (tmp_path / "work" / "jobs" / "e1.bundle.log").read_text()


@pytest.mark.parametrize(
    "title, kind, message",
    [
        ("limited", "rate_limited", "usage limit"),
        ("dated", "rate_limited", "usage limit"),
        ("outage", "unavailable", "no answer"),
        ("killed", "crash", "memory"),
        ("broken", "crash", "exit 3"),
    ],
)
def test_subprocess_runner_reports_failures(tmp_path, title, kind, message):
    with pytest.raises(AnalysisFailed, match=message) as failure:
        run_child(tmp_path, title)
    assert failure.value.kind == kind
    if title == "limited":
        assert failure.value.retry_after == 7200 and not failure.value.dated
    if title == "dated":
        assert failure.value.dated and 86400 < failure.value.retry_after <= 2 * 86400
    if kind == "unavailable":
        assert (failure.value.completed, failure.value.total) == (2, 5)


def test_subprocess_runner_can_be_stopped(tmp_path):
    runner = SubprocessRunner([sys.executable, "-c", "import time; time.sleep(30)"])
    threading.Timer(0.3, runner.stop).start()
    started = time.monotonic()
    with pytest.raises(AnalysisFailed, match=f"exit {-signal.SIGTERM}"):
        runner(request_for(tmp_path), lambda *_: None)
    assert time.monotonic() - started < 10


def test_subprocess_runner_gives_up_after_the_time_limit(tmp_path):
    runner = SubprocessRunner([sys.executable, "-c", "import time; time.sleep(30)"], timeout_s=0.5)
    with pytest.raises(AnalysisFailed, match="was stopped"):
        runner(request_for(tmp_path), lambda *_: None)


def test_the_child_does_not_get_the_jellyfin_key(tmp_path, monkeypatch):
    monkeypatch.setenv("JELLYFIN_API_KEY", "s3cret")
    code = "import os, sys; sys.stderr.write(f'key={os.environ.get(\'JELLYFIN_API_KEY\')}'); sys.exit(2)"
    with pytest.raises(AnalysisFailed, match="key=None"):
        SubprocessRunner([sys.executable, "-c", code])(request_for(tmp_path), lambda *_: None)


def test_english_beside_a_lone_subtitle_is_context(tmp_path, monkeypatch):
    seen = {}

    def fake(cues, info, lexicon, provider, **options):
        seen.update(options)
        return make_bundle(info)

    stub_modules(monkeypatch, Provider(), fake)
    request = request_for(tmp_path)
    english = "1\n00:00:01,000 --> 00:00:02,000\nLeave the package.\n"
    (tmp_path / "ep.en.srt").write_text(english, encoding="utf-8")
    run_analysis(request, lambda *_: None)
    assert [c.text for c in seen["english_context"]] == ["Leave the package."]


@pytest.mark.parametrize(
    "hint, seconds",
    [
        ("in 2 hours 30 minutes", 9000),
        ("in 45 seconds", 45),
        ("in 1 day", 86400),
        ("at 3:45 pm", 3 * 3600 + 45 * 60),
        ("at 11:00 AM", 23 * 3600),
        ("at Dec 25th, 2026 9:00 AM", 2 * 86400 + 21 * 3600),
        ("AT DEC 28TH, 2026 3:45 PM", 6 * 86400 + 3 * 3600 + 45 * 60),
        ("at December 22nd, 2026 1:00 pm", 3600),
        ("at Jan 2nd 9:00 AM", 10 * 86400 + 21 * 3600),  # no year: the next one
        ("at Dec 1st, 2026 3:45 PM", None),  # passed
        ("at Foo 1st, 2026 3:45 PM", None),
        ("at Feb 30th, 2027 3:45 PM", None),
        (None, None),
    ],
)
def test_retry_after_seconds(hint, seconds):
    assert retry_after_seconds(hint, now=datetime(2026, 12, 22, 12, 0)) == seconds


def test_failures_are_sorted_by_name():
    assert describe_failure(LLMNotLoggedIn("x")).kind == "not_logged_in"
    assert describe_failure(jobs_module.module("media").NoSubtitleError("x")).kind == "no_subtitle"
    assert describe_failure(jobs_module.module("lexicon").LexiconMissing("x")).kind == "lexicon"
    assert describe_failure(ValueError("x")).message == "ValueError: x"
