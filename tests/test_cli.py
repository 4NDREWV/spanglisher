"""The `spanglisher` command. The lexicon and the analysis are stubbed, as in test_service."""

import json
import os
import sys
import types
from pathlib import Path

import pytest

from spanglisher import cli
from spanglisher.config import Config, parse_path_map
from spanglisher.learner import Learner
from spanglisher.llm import LLMRateLimited
from tests.fake_jellyfin import FakeJellyfin, make_item, serve
from tests.test_service import LINES, StubLexicon, make_bundle

SRT = "".join(
    f"{n}\n00:00:0{n},000 --> 00:00:0{n},900\n{text}\n\n" for n, text in enumerate(LINES, 1)
)
ENGLISH = "1\n00:00:01,000 --> 00:00:01,900\nLeave the package.\n"


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith(("SPANGLISHER_", "JELLYFIN_")) or name == "CODEX_HOME":
            monkeypatch.delenv(name)
    monkeypatch.setenv("SPANGLISHER_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("SPANGLISHER_CODEX_BIN", "/nonexistent/codex")  # the guards of conftest.py, again
    monkeypatch.setenv("SPANGLISHER_CLAUDE_BIN", "/nonexistent/claude")
    return tmp_path


@pytest.fixture
def analysis(monkeypatch):
    """Stubs for the lexicon and the analysis; records what the analysis was given."""
    seen = {}

    def analyze_episode(cues, info, lexicon, provider, **options):
        seen.update(cues=cues, info=info, provider=provider, **options)
        if seen.get("fail"):
            raise seen["fail"]
        bundle = make_bundle(info, translated=False)
        for unit in bundle.units:
            if unit.surface == "esquina":
                unit.zipf = unit.z_eff = 4.5  # known at B2, not at A2
        return bundle

    lexicon = types.ModuleType("spanglisher.lexicon")
    lexicon.Lexicon = StubLexicon
    pipeline = types.ModuleType("spanglisher.pipeline")
    pipeline.analyze_episode = analyze_episode
    for stub in (lexicon, pipeline):
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    return seen


def gloss(tmp_path: Path, *options: str, source: Path | None = None) -> tuple[int, str]:
    source = source or tmp_path / "Show.S01E02.es.srt"
    if not source.exists():
        source.write_text(SRT, encoding="utf-8")
    output = tmp_path / "out" / "glossed.srt"
    code = cli.main(["gloss", str(source), "-o", str(output), "--provider", "dictionary", *options])
    return code, output.read_text(encoding="utf-8") if output.exists() else ""


def test_gloss_writes_the_file_and_reports_time_and_tokens(env, analysis, capsys):
    english = env / "en.srt"
    english.write_text(ENGLISH, encoding="utf-8")
    bundle = env / "bundle.json"
    code, text = gloss(env, "--english", str(english), "--bundle", str(bundle))
    assert code == 0
    assert "paquete [package]" in text and "esquina [corner]" in text
    out = capsys.readouterr().out
    assert "3 glosses" in out and "Tokens: 0 in, 0 out" in out and "Time:" in out
    assert json.loads(bundle.read_text())["episode"]["series"] == "Show"
    assert [c.text for c in analysis["cues"]] == LINES and analysis["provider"] is None
    assert [c.text for c in analysis["english_context"]] == ["Leave the package."]
    info = analysis["info"]
    assert (info.series, info.season, info.episode) == ("Show", 1, 2)
    assert not (env / "data" / "learner.sqlite").exists()  # a temporary learner


def test_level_and_help_amount_change_what_is_glossed(env, analysis):
    assert "[corner]" in gloss(env)[1]
    assert "[corner]" not in gloss(env, "--level", "B2")[1]
    assert "[corner]" in gloss(env, "--level", "B2", "--help-amount", "more")[1]


def test_use_learner_applies_saved_taps(env, analysis):
    learner = Learner(env / "data" / "learner.sqlite", StubLexicon())
    paquete = next(u for u in make_bundle_units() if u.surface == "paquete")
    learner.record_tap("e1", paquete, "stop")
    learner.close()
    code, text = gloss(env, "--use-learner", "--title", "Mi serie")
    assert code == 0 and "[package]" not in text and "[corner]" in text
    assert analysis["info"].title == "Mi serie"


def make_bundle_units():
    from spanglisher.models import EpisodeInfo

    return make_bundle(EpisodeInfo(id="e1", title="e1")).units


def test_a_video_input_uses_its_sidecar_subtitle(env, analysis):
    video = env / "Film.mkv"
    video.write_bytes(b"not really a video")
    (env / "Film.es.srt").write_text(SRT, encoding="utf-8")
    code, text = gloss(env, source=video)
    assert code == 0 and "[package]" in text


def test_gloss_keeps_the_subtitles_that_belong_to_a_video(env, analysis):
    video = env / "Film.mkv"
    video.write_bytes(b"not really a video")
    sidecar = env / "Film.es.srt"
    sidecar.write_text(SRT, encoding="utf-8")
    assert cli.main(["gloss", str(video), "-o", str(sidecar), "--provider", "dictionary"]) == 2
    assert sidecar.read_text(encoding="utf-8") == SRT
    ours = str(env / "Film.Glossed.es.srt")
    for _ in range(2):  # our own output may be replaced
        assert cli.main(["gloss", str(video), "-o", ours, "--provider", "dictionary"]) == 0


@pytest.mark.parametrize("option", [[], ["--english"]])
def test_gloss_never_overwrites_an_original(env, analysis, option, capsys):
    source = env / "a.srt"
    source.write_text(SRT, encoding="utf-8")
    english = env / "en.srt"
    english.write_text(ENGLISH, encoding="utf-8")
    target = english if option else source
    extra = ["--english", str(english)] if option else []
    assert cli.main(["gloss", str(source), "-o", str(target), *extra]) == 2
    assert target.read_text(encoding="utf-8") in (SRT, ENGLISH)
    assert "overwrite" in capsys.readouterr().err


@pytest.mark.parametrize(
    "setup, message",
    [
        (lambda seen: seen.update(fail=LLMRateLimited("usage limit reached")), "same command later"),
        (lambda seen: None, "No such file"),
    ],
)
def test_gloss_failures_are_one_line(env, analysis, setup, message, capsys):
    setup(analysis)
    source = env / "a.srt"
    if "later" in message:
        source.write_text(SRT, encoding="utf-8")
    assert cli.main(["gloss", str(source), "-o", str(env / "o.srt")]) == 1
    error = capsys.readouterr().err
    assert message in error and "Traceback" not in error


def test_a_bad_setting_stops_every_command(env, monkeypatch, capsys):
    monkeypatch.setenv("SPANGLISHER_PROVIDER", "gpt")
    assert cli.main(["doctor"]) == 2
    assert "SPANGLISHER_PROVIDER" in capsys.readouterr().err


def test_parser(capsys):
    args = cli.build_parser().parse_args(["serve"])
    assert (args.host, args.port) == ("0.0.0.0", 8080)
    assert cli.build_parser().parse_args(["_analyze", "r.json"]).request == Path("r.json")
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--help"])
    assert "_analyze" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["gloss", "a.srt", "-o", "b.srt", "--level", "C2"])


def test_serve_runs_the_app(env, monkeypatch):
    import uvicorn

    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: started.update(app=app, **options))
    assert cli.main(["serve", "--port", "9000"]) == 0
    assert (started["host"], started["port"]) == ("0.0.0.0", 9000)
    services = started["app"].state.services
    assert services.config.data_dir == env / "data"
    assert services.lexicon_builder.path == env / "data" / "lexicon.sqlite"


def test_a_failed_background_build_says_why(env, monkeypatch, capsys):
    def build_if_missing(out, **options):
        raise OSError("no space left on device")

    builder = types.ModuleType("spanglisher.lexicon_build")
    builder.build_if_missing = build_if_missing
    monkeypatch.setitem(sys.modules, "spanglisher.lexicon_build", builder)
    assert cli.main(["_build-lexicon", str(env / "lexicon.sqlite")]) == 1
    assert capsys.readouterr().out == "OSError: no space left on device\n"


def test_build_lexicon_writes_into_the_data_folder(env, monkeypatch):
    calls = []
    builder = types.ModuleType("spanglisher.lexicon_build")
    builder.build = lambda out, **options: calls.append((out, options["kaikki"]))
    monkeypatch.setitem(sys.modules, "spanglisher.lexicon_build", builder)
    assert cli.main(["build-lexicon", "--kaikki", "k.jsonl"]) == 0
    assert calls == [(env / "data" / "lexicon.sqlite", Path("k.jsonl"))]


# doctor


def script(path: Path, body: str) -> str:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def healthy(env, monkeypatch):
    """A machine where everything the doctor looks at works."""
    media = env / "media"
    media.mkdir()
    (env / "data").mkdir()
    (env / "data" / "lexicon.sqlite").write_bytes(b"x")
    lexicon = types.ModuleType("spanglisher.lexicon")
    lexicon.Lexicon = lambda path: types.SimpleNamespace(forms=lambda word: ["ir"])
    monkeypatch.setitem(sys.modules, "spanglisher.lexicon", lexicon)
    monkeypatch.setattr(cli, "_SPACY_CHECK", "print('PRON VERB')")
    tool = script(env / "ffmpeg", "echo ffmpeg version 7")
    codex = script(
        env / "codex",
        'case "$1" in --version) echo codex-cli 0.179.0;; login) echo Logged in using ChatGPT;; esac',
    )
    monkeypatch.setenv("SPANGLISHER_FFMPEG", tool)
    monkeypatch.setenv("SPANGLISHER_FFPROBE", tool)
    monkeypatch.setenv("SPANGLISHER_CODEX_BIN", codex)
    monkeypatch.setenv("SPANGLISHER_MEDIA", str(media))
    return env


def doctor(capsys) -> tuple[int, dict[str, str]]:
    code = cli.main(["doctor"])
    out = capsys.readouterr().out
    found = {}
    for line in out.splitlines():
        if line[:4].strip() in ("OK", "WARN", "FAIL"):
            name = line[6:].split(":")[0]
            found[name] = f"{line[:4].strip()} {line.split(': ', 1)[1]}"
    return code, found


def status(found: dict[str, str]) -> dict[str, str]:
    return {name: line.split()[0] for name, line in found.items()}


def test_doctor_on_a_working_machine(healthy, capsys):
    code, found = doctor(capsys)
    assert code == 0, found
    assert status(found) == {
        "platform": "OK", "data folder": "OK", "lexicon": "OK", "spaCy": "OK", "ffmpeg": "OK",
        "ffprobe": "OK", "codex": "OK", "Jellyfin": "WARN", "media folder": "OK",
    }
    assert "byte memory pages" in found["platform"] and "PRON VERB" in found["spaCy"]


def test_doctor_fails_on_missing_essentials(env, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_SPACY_CHECK", "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)")
    monkeypatch.setenv("SPANGLISHER_FFMPEG", str(env / "nope"))
    monkeypatch.setenv("SPANGLISHER_FFPROBE", str(env / "nope"))
    monkeypatch.setenv("SPANGLISHER_CODEX_BIN", str(env / "nope"))
    code, found = doctor(capsys)
    assert code == 1
    assert status(found) == {
        "platform": "OK", "data folder": "OK", "lexicon": "FAIL", "spaCy": "FAIL", "ffmpeg": "FAIL",
        "ffprobe": "FAIL", "codex": "WARN", "Jellyfin": "WARN", "media folder": "FAIL",
    }
    assert "signal 11" in found["spaCy"]


def test_doctor_warns_when_codex_is_not_logged_in(healthy, capsys):
    script(healthy / "codex", 'case "$1" in --version) echo codex-cli 1;; login) exit 1;; esac')
    code, found = doctor(capsys)
    assert code == 0 and found["codex"].startswith("WARN") and "not logged in" in found["codex"]


@pytest.mark.parametrize("answer, expected", [
    ('{"loggedIn": true, "authMethod": "claude.ai"}', "OK"),
    ('{"loggedIn": false, "authMethod": "none"}', "WARN"),
])
def test_doctor_checks_an_installed_claude(healthy, capsys, monkeypatch, answer, expected):
    claude = script(healthy / "claude", f"case \"$1\" in --version) echo 2.1.355;; auth) echo '{answer}';; esac")
    monkeypatch.setenv("SPANGLISHER_CLAUDE_BIN", claude)
    code, found = doctor(capsys)
    assert code == 0 and found["claude"].startswith(expected)


def test_doctor_mentions_a_chosen_claude_that_is_missing(healthy, capsys, monkeypatch):
    monkeypatch.setenv("SPANGLISHER_PROVIDER", "claude")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "claude: Claude Code was not found" in out and "WITH_CLAUDE=1" in out
    assert "codex: not used (claude is chosen)" in out


def test_gloss_follows_the_choice_made_in_the_web_app(env, analysis, capsys):
    source = env / "a.es.srt"
    source.write_text(SRT, encoding="utf-8")
    (env / "data").mkdir()
    (env / "data" / "llm.json").write_text('{"provider": "claude"}')
    assert cli.main(["gloss", str(source), "-o", str(env / "o.srt")]) == 1  # no Claude to use
    assert "Claude Code is not installed" in capsys.readouterr().err


def test_the_real_spacy_model_loads():
    [check] = cli.check_spacy(Config(data_dir=Path("unused")))
    assert check.status == "OK", check.detail


@pytest.mark.parametrize(
    "key, mapping, expected",
    [
        ("test-key", "/jelly={media}", {"Jellyfin": "OK"}),
        ("wrong", "/jelly={media}", {"Jellyfin": "FAIL"}),
        ("test-key", "/jelly={media}/elsewhere", {"Jellyfin": "OK", "video paths": "FAIL"}),
    ],
)
def test_doctor_checks_jellyfin_and_its_paths(tmp_path, key, mapping, expected):
    (tmp_path / "a.mkv").write_bytes(b"x")
    fake = FakeJellyfin([make_item("/jelly/a.mkv", "A")])
    with serve(fake.app) as url:
        config = Config(
            data_dir=tmp_path, jellyfin_url=url, jellyfin_api_key=key,
            path_map=parse_path_map(mapping.format(media=tmp_path)),
        )
        checks = cli.check_jellyfin(config)
    assert {c.name: c.status for c in checks} == expected


def test_doctor_warns_about_an_unreachable_jellyfin_and_a_read_only_folder(tmp_path):
    config = Config(data_dir=tmp_path, jellyfin_url="http://127.0.0.1:1", jellyfin_api_key="k",
                    media_dir=tmp_path / "media")
    assert [c.status for c in cli.check_jellyfin(config)] == ["WARN"]
    assert [c.status for c in cli.check_media(config)] == ["FAIL"]  # does not exist
    (tmp_path / "media").mkdir(mode=0o555)
    if os.geteuid() != 0:
        assert [c.status for c in cli.check_media(config)] == ["WARN"]
