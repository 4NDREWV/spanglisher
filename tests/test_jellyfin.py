import json
import logging
import os
import time
from pathlib import Path

import pytest

from spanglisher.config import Config, parse_path_map
from spanglisher.jellyfin import JellyfinAuthError, JellyfinClient, JellyfinError, JellyfinUnreachable
from spanglisher.library import (
    FolderLibrary,
    JellyfinLibrary,
    glossed_target,
    inside,
    map_path,
    parse_name,
    split_language,
)
from tests.fake_jellyfin import FakeJellyfin, fake_id, make_item, serve

KEY = "0123456789abcdef-secret"
ITEMS = [
    make_item("/jelly/tv/Show/S01/Show.S01E01.mkv", "Pilot", series="Show", season=1, episode=1),
    make_item("/jelly/tv/Show/S01/Show.S01E02.mkv", "Two", series="Show", season=1, episode=2),
    make_item("/jelly/tv/Show/S01/Show.S01E03.mkv", "Three", series="Show", season=1, episode=3),
    make_item("/jelly/films/Film.mkv", "Film"),
]


@pytest.fixture
def fake():
    return FakeJellyfin(ITEMS, api_key=KEY, users=("ana", "Luis"))


@pytest.fixture
def url(fake):
    with serve(fake.app) as address:
        yield address


@pytest.fixture
def client(url):
    client = JellyfinClient(url, KEY, page_size=3)
    yield client
    client.close()


def test_users_and_the_default_user(client):
    assert [u.name for u in client.users()] == ["ana", "Luis"]
    assert client.resolve_user().name == "ana"
    assert client.resolve_user("luis").name == "Luis"
    with pytest.raises(JellyfinError, match="no user named 'eva'"):
        client.resolve_user("eva")


def test_a_wrong_key_is_a_typed_error_that_hides_the_key(url, caplog):
    caplog.set_level(logging.DEBUG)
    client = JellyfinClient(url, "wrong-key-value")
    with pytest.raises(JellyfinAuthError) as failure:
        client.users()
    assert "wrong-key-value" not in str(failure.value)
    assert "wrong-key-value" not in caplog.text
    client.close()


def test_the_key_never_reaches_the_log(client, caplog):
    caplog.set_level(logging.DEBUG)
    client.users()
    client.items()
    assert KEY not in caplog.text
    config = Config(data_dir=Path("/d"), jellyfin_api_key=KEY)
    assert KEY not in repr(config)


@pytest.mark.parametrize("key", ['a"b', "a\nb", "clé", ""])
def test_a_key_that_could_break_the_header_is_refused(key):
    with pytest.raises(JellyfinError):
        JellyfinClient("http://localhost:1", key)


def test_unreachable_and_not_jellyfin():
    client = JellyfinClient("http://user:password@127.0.0.1:1", KEY, connect_timeout=0.5)
    with pytest.raises(JellyfinUnreachable) as failure:
        client.users()
    assert "127.0.0.1:1" in str(failure.value) and "password" not in str(failure.value)
    with pytest.raises(JellyfinError):
        JellyfinClient("ftp://host", KEY)


def test_server_errors_are_typed(fake, client):
    fake.fail_status = 500
    with pytest.raises(JellyfinError, match="500"):
        client.sessions()


def test_items_are_read_page_by_page(fake, client):
    fake.played.add(("ana", ITEMS[0]["Id"]))
    items = client.items(client.resolve_user().id)
    assert [i.name for i in items] == ["Pilot", "Two", "Three", "Film"]
    assert [i.played for i in items] == [True, False, False, False]
    assert (items[0].series, items[0].season, items[0].episode) == ("Show", 1, 1)
    pages = [query for _, path, query in fake.requests if path == "/Items"]
    assert [q["startIndex"] for q in pages] == ["0", "3"]
    assert pages[0]["includeItemTypes"] == "Episode,Movie" and "Path" in pages[0]["fields"]


def test_sessions_commands_and_refresh(fake, client):
    fake.play(ITEMS[1]["Id"], user="Luis", position_s=12.5)
    [session] = client.sessions()
    assert session.item_id == ITEMS[1]["Id"] and session.user_name == "Luis"
    assert 125_000_000 <= session.position_ticks < 135_000_000
    assert session.supports_remote_control and session.can_seek and not session.is_paused
    assert session.last_playback_checkin.tzinfo is not None
    client.send_playstate("tv1", "pause")
    client.send_playstate("tv1", "seek", 42_000)
    client.send_playstate("tv1", "play")
    assert fake.commands == [("tv1", "Pause", None), ("tv1", "Seek", 420_000_000), ("tv1", "Unpause", None)]
    client.refresh_item(ITEMS[1]["Id"])
    assert fake.refreshed == [ITEMS[1]["Id"]]
    assert [q for m, p, q in fake.requests if p.endswith("/Refresh")] == [{"metadataRefreshMode": "Default"}]


def test_library_maps_paths_and_marks_watched(fake, client):
    fake.played.add(("Luis", ITEMS[0]["Id"]))
    path_map = parse_path_map("/jelly=/media,/jelly/films=/films")
    library = JellyfinLibrary(client, path_map=path_map, user_name="luis")
    episodes = {e.title: e for e in library.episodes()}
    assert episodes["Pilot"].video_path == Path("/media/tv/Show/S01/Show.S01E01.mkv")
    assert episodes["Film"].video_path == Path("/films/Film.mkv")  # the longest prefix wins
    assert episodes["Pilot"].played and not episodes["Two"].played
    assert library.video_path(fake_id("/jelly/films/Film.mkv")) == Path("/films/Film.mkv")
    assert library.episode("unknown") is None
    library.subtitle_written(ITEMS[0]["Id"])
    assert fake.refreshed == [ITEMS[0]["Id"]]


def test_library_caches_and_survives_an_outage(fake, client):
    now = [0.0]
    library = JellyfinLibrary(client, clock=lambda: now[0])
    assert len(library.episodes()) == 4
    library.episodes()
    assert sum(path == "/Items" for _, path, _ in fake.requests) == 2  # one load of two pages
    now[0] += 31
    fake.fail_status = 503
    assert len(library.episodes()) == 4  # the previous list
    now[0] += 31
    fake.fail_status = None
    fake.items.append(make_item("/jelly/films/New.mkv", "New"))
    assert len(library.episodes()) == 5


def test_peek_does_not_wait_for_a_slow_server(fake, client):
    library = JellyfinLibrary(client)
    fake.delay_s = 0.6
    started = time.monotonic()
    assert library.peek(ITEMS[0]["Id"]) is None
    assert time.monotonic() - started < 0.5
    fake.delay_s = 0
    while (found := library.peek(ITEMS[0]["Id"])) is None:  # the reload finishes by itself
        assert time.monotonic() - started < 5
    assert found.title == "Pilot"


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/media/tv/a.mkv", "/data/a.mkv"),
        ("/media/tvshows/a.mkv", "/all/tvshows/a.mkv"),  # "/media/tv" is not a prefix of "/media/tvshows"
        ("/elsewhere/a.mkv", "/elsewhere/a.mkv"),
        ("D:\\Media\\a.mkv", "/win/a.mkv"),
    ],
)
def test_path_map(path, expected):
    path_map = parse_path_map("/media=/all, /media/tv/=/data, D:\\Media=/win")
    assert map_path(path, path_map) == Path(expected)


@pytest.mark.parametrize("text", ["/media", "=/media", "/media=relative"])
def test_bad_path_map(text):
    with pytest.raises(ValueError):
        parse_path_map(text)


def test_config_from_env():
    config = Config.from_env(
        {
            "SPANGLISHER_DATA": "/data",
            "SPANGLISHER_MEDIA": "/media",
            "SPANGLISHER_PATH_MAP": "/jelly=/media",
            "JELLYFIN_URL": "nas:8096/",
            "JELLYFIN_API_KEY": "k",
            "SPANGLISHER_CODEX_MODEL": "",
        }
    )
    assert config.jellyfin_url == "http://nas:8096" and config.jellyfin_configured
    assert config.codex_model is None and config.provider == "auto"
    assert config.media_roots == (Path("/media"),)
    assert config.lexicon_path == Path("/data/lexicon.sqlite")
    assert not Config.from_env({}).jellyfin_configured
    with pytest.raises(ValueError):
        Config.from_env({"SPANGLISHER_PROVIDER": "gpt"})


@pytest.mark.parametrize(
    "stem, folders, expected",
    [
        ("Show.S01E02.The.Title.1080p.WEB-DL", (), ("The Title", "Show", 1, 2)),
        ("La casa 2x05", (), ("Episode 5", "La casa", 2, 5)),
        ("S03E04 - Final", ("Show Name", "Season 3"), ("Final", "Show Name", 3, 4)),
        ("A_Film.2019.720p.x264-GRP", (), ("A Film 2019", None, None, None)),
    ],
)
def test_parse_name(stem, folders, expected):
    assert parse_name(stem, folders) == expected


@pytest.mark.parametrize(
    "stem, expected",
    [("Ep.es.forced", ("Ep", "es")), ("Ep.es-ES", ("Ep", "es-es")), ("Ep.en", ("Ep", "en")),
     ("Ep.sdh", ("Ep", "")), ("Ep.Part.Two", ("Ep.Part.Two", "")), ("es", ("es", ""))],
)
def test_split_language(stem, expected):
    assert split_language(stem) == expected


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    return path


def test_folder_library_lists_videos_and_lone_spanish_subtitles(tmp_path):
    media, outside = tmp_path / "media", tmp_path / "outside"
    touch(media / "Show" / "Show.S01E01.mkv")
    touch(media / "Show" / "Show.S01E01.es.srt")  # belongs to the video
    touch(media / "Show" / "Show.S01E01.Glossed.es.srt")
    touch(media / "Show" / "Show.S01E02.es.srt")  # no video
    touch(media / "Show" / "Show.S01E02.es-ES.srt")  # the same episode, preferred
    touch(media / "Show" / "Show.S01E02.en.srt")
    touch(media / "Show" / "Show.S01E02.Glossed.es.srt")
    touch(media / "Show" / "Only.English.en.srt")
    touch(media / "Film.MP4")
    touch(media / "notes.txt")
    touch(media / ".trash" / "Old.mkv")
    touch(outside / "Secret.mkv")
    (media / "link.mkv").symlink_to(outside / "Secret.mkv")
    (media / "linked-dir").symlink_to(outside)

    library = FolderLibrary(media)
    episodes = library.episodes()
    assert sorted(str((e.video_path or e.subtitle_path).relative_to(media)) for e in episodes) == [
        "Film.MP4",
        "Show/Show.S01E01.mkv",
        "Show/Show.S01E02.es-ES.srt",
    ]
    lone = next(e for e in episodes if e.subtitle_path)
    assert (lone.series, lone.season, lone.episode, lone.video_path) == ("Show", 1, 2, None)
    assert glossed_target(lone) == media / "Show" / "Show.S01E02.Glossed.es.srt"
    video = next(e for e in episodes if e.season == 1 and e.video_path)
    assert glossed_target(video) == media / "Show" / "Show.S01E01.Glossed.es.srt"
    # ids depend only on the path below the root
    assert [e.id for e in FolderLibrary(media).episodes()] == [e.id for e in episodes]
    assert library.video_path(video.id) == video.video_path
    assert library.episode("../etc") is None
    assert FolderLibrary(None).episodes() == []


def test_a_file_name_that_is_not_utf8_does_not_break_the_list(tmp_path):
    (tmp_path / os.fsdecode(b"Canci\xf3n.mkv")).write_bytes(b"x")
    [episode] = FolderLibrary(tmp_path).episodes()
    json.dumps(episode.info().model_dump(), ensure_ascii=False).encode("utf-8")
    assert episode.title == "Canci?n" and episode.video_path.is_file()


def test_inside_follows_symlinks(tmp_path):
    (tmp_path / "media").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "media" / "out").symlink_to(tmp_path / "elsewhere")
    assert inside(tmp_path / "media" / "new.srt", (tmp_path / "media",))
    assert not inside(tmp_path / "media" / "out" / "new.srt", (tmp_path / "media",))
    assert not inside(tmp_path / "media" / ".." / "x", (tmp_path / "media",))
    assert not inside(tmp_path / "media" / "x", ())
