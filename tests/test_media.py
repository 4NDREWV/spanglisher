import os
import subprocess

import pytest
from static_ffmpeg import run

from spanglisher.media import NoSubtitleError, find_english_subtitle, find_spanish_subtitle, glossed_path
from spanglisher.subs import load


@pytest.fixture(autouse=True, scope="module")
def binaries():
    ffmpeg, ffprobe = run.get_or_fetch_platform_executables_else_raise()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SPANGLISHER_FFMPEG", ffmpeg)
        patch.setenv("SPANGLISHER_FFPROBE", ffprobe)
        yield


def srt(text):
    return f"1\n00:00:00,200 --> 00:00:01,500\n{text}\n"


def make_video(path, tracks):
    """Mux a 2 s video with the given (language, title, disposition, text) subtitle tracks."""
    command = [os.environ["SPANGLISHER_FFMPEG"], "-nostdin", "-v", "error", "-y",
               "-f", "lavfi", "-i", "testsrc=duration=2:size=64x64:rate=5"]
    for n, track in enumerate(tracks):
        source = path.parent / f"src{n}.srt"
        source.write_text(srt(track[3]), encoding="utf-8")
        command += ["-i", str(source)]
    command += ["-map", "0:v"]
    for n, (language, title, disposition, _) in enumerate(tracks):
        command += ["-map", f"{n + 1}:s", f"-metadata:s:s:{n}", f"language={language}",
                    f"-metadata:s:s:{n}", f"title={title}", f"-disposition:s:{n}", disposition]
    subprocess.run([*command, "-c:v", "mpeg4", "-c:s", "srt", str(path)], check=True, timeout=60)
    return path


TRACKS = [
    ("spa", "Forzados", "forced", "Forzado."),
    ("spa", "Latinoamérica", "0", "Ustedes."),
    ("spa", "Castellano", "0", "Vosotros."),
    ("eng", "English", "0", "You all."),
]


@pytest.fixture
def video(tmp_path):
    folder = tmp_path / "My Show [2020]"
    folder.mkdir()
    return make_video(folder / "Ep 1 [1080p].mkv", TRACKS)


def test_embedded(video, tmp_path):
    spanish = find_spanish_subtitle(video, tmp_path / "work")
    assert spanish.kind == "embedded"
    assert "Castellano" in spanish.detail
    assert [c.text for c in load(spanish.path)] == ["Vosotros."]
    english = find_english_subtitle(video, tmp_path / "work")
    assert [c.text for c in load(english.path)] == ["You all."]


def test_sidecar_preferences(video, tmp_path):
    def add(tag):
        path = video.with_name(f"{video.stem}{tag}.srt")
        path.write_text(srt("x"), encoding="utf-8")
        return path

    def found():
        return find_spanish_subtitle(video, tmp_path / "work")

    add(".Glossed.es")
    add(".es.forced")
    assert found().kind == "embedded"  # a forced sidecar loses to a full embedded track
    add("")
    assert found().kind == "embedded"  # an untagged sidecar may be English, so a tagged track wins
    for tag in (".es-419", ".es.sdh", ".spa", ".es-ES"):
        path = add(tag)
        assert found().path == path, tag
    english = add(".en")
    assert find_english_subtitle(video, tmp_path / "work").path == english


def test_image_tracks_need_ocr(tmp_path, monkeypatch):
    video = tmp_path / "a.mkv"
    video.touch()
    streams = [{"index": 2, "codec_name": "hdmv_pgs_subtitle", "tags": {"language": "spa"}}]
    monkeypatch.setattr("spanglisher.media._probe", lambda _: streams)
    with pytest.raises(NoSubtitleError, match="OCR"):
        find_spanish_subtitle(video, tmp_path / "work")


def test_nothing_found(tmp_path):
    video = make_video(tmp_path / "a.mkv", [])
    with pytest.raises(NoSubtitleError, match="no Spanish subtitle"):
        find_spanish_subtitle(video, tmp_path / "work")
    assert find_english_subtitle(video, tmp_path / "work") is None


def test_untagged_sidecar_without_tracks(tmp_path):
    video = make_video(tmp_path / "a.mkv", [])
    path = tmp_path / "a.srt"
    path.write_text(srt("x"), encoding="utf-8")
    assert find_spanish_subtitle(video, tmp_path / "work").path == path


def test_broken_video(tmp_path):
    video = tmp_path / "a.mkv"
    video.write_bytes(b"not a video")
    with pytest.raises(NoSubtitleError, match="failed"):
        find_spanish_subtitle(video, tmp_path / "work")


def test_glossed_path(tmp_path):
    assert glossed_path(tmp_path / "Ep.1 [x].mkv") == tmp_path / "Ep.1 [x].Glossed.es.srt"
