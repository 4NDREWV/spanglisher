"""Find the subtitle for a video: a sidecar file first, then an embedded text track."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SIDECAR_SUFFIXES = (".srt", ".vtt", ".ass", ".ssa")
TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
IMAGE_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"}

PROBE_TIMEOUT_S = 120
# Extraction reads the whole file, which is slow for a large video on a network share.
EXTRACT_TIMEOUT_S = 600

_FORCED = {"forced", "forzado", "forzados", "forzada", "forzadas"}
_SDH = {"sdh", "hi", "cc", "sordos"}
_FLAGS = _FORCED | _SDH | {"default", "full"}
_SPAIN = {"es-es", "castellano", "spain", "españa", "castilian", "european", "europeo"}
_LATAM = {"es-419", "419", "es-mx", "es-us", "es-ar", "es-co", "es-cl", "latino", "latin", "latam",
          "latinoamérica", "latinoamerica", "latinoamericano", "méxico", "mexico"}
_SPANISH = {"es", "spa", "esp", "spanish", "español", "espanol"} | _SPAIN - {"spain", "european"} | {
    "es-419", "es-mx", "es-us", "es-ar", "es-co", "es-cl"}
_ENGLISH = {"en", "eng", "english", "en-us", "en-gb", "inglés", "ingles"}


class NoSubtitleError(Exception):
    """No usable subtitle; the message says why."""


@dataclass(frozen=True)
class SubtitleSource:
    path: Path
    kind: Literal["sidecar", "embedded"]
    detail: str


def glossed_path(video: Path) -> Path:
    return video.with_name(f"{video.stem}.Glossed.es.srt")


def _words(text: str) -> set[str]:
    text = re.sub(r"(?<![a-z])es_(es|419|mx|us)(?![a-z0-9])", r"es-\1", text.lower())
    return set(re.findall(r"[\w-]+", text.replace("_", " ")))


def _rank(words: set[str], forced: bool = False, sdh: bool = False) -> tuple[bool, int, bool]:
    """Lower is better: full before forced, Spain before unspecified before Latin America, non-SDH first."""
    region = 2 if words & _LATAM else 0 if words & _SPAIN else 1
    return (forced or bool(words & _FORCED), region, sdh or bool(words & _SDH))


def _sidecars(video: Path, languages: set[str], untagged: bool) -> list[tuple[tuple, Path]]:
    """Matching sidecar files as (rank, path), best first."""
    if not video.parent.is_dir():
        return []
    prefix = f"{video.stem}."
    found = []
    for path in video.parent.iterdir():
        name = path.name
        suffix = path.suffix.lower()
        if suffix not in SIDECAR_SUFFIXES or not name.startswith(prefix) or not path.is_file():
            continue
        if ".glossed." in name.lower():
            continue
        words = _words(name[len(prefix) : -len(suffix)])
        tagged = bool(words & languages)
        if not tagged and not (untagged and words <= _FLAGS):
            continue
        rank = _rank(words)
        found.append(((not tagged, *rank, SIDECAR_SUFFIXES.index(suffix), name), path))
    return sorted(found)


def _run(command: list[str], timeout: int) -> str:
    tool = Path(command[0]).name
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL
        )
    except FileNotFoundError as error:
        raise NoSubtitleError(f"{tool} was not found; install ffmpeg to read embedded subtitles") from error
    except subprocess.TimeoutExpired as error:
        raise NoSubtitleError(f"{tool} timed out after {timeout} s") from error
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()[-500:]
        raise NoSubtitleError(f"{tool} failed: {message or f'exit code {result.returncode}'}")
    return result.stdout.decode("utf-8", "replace")


def _probe(video: Path) -> list[dict]:
    """The subtitle streams of the video."""
    if not video.is_file():
        raise NoSubtitleError(f"video file not found: {video}")
    ffprobe = os.environ.get("SPANGLISHER_FFPROBE") or "ffprobe"
    output = _run(
        [ffprobe, "-v", "error", "-of", "json", "-show_streams", "-select_streams", "s", f"file:{video}"],
        PROBE_TIMEOUT_S,
    )
    return json.loads(output).get("streams", [])


def _tracks(streams: list[dict], languages: set[str]) -> list[tuple[tuple, dict]]:
    """Streams in one of the languages as (rank, stream), best first."""
    found = []
    for stream in streams:
        tags = {key.lower(): value for key, value in stream.get("tags", {}).items()}
        language = tags.get("language", "").lower()
        title = tags.get("title", "")
        words = _words(title) | ({language} if language else set())
        # The title only identifies the language when the language tag is missing.
        if language in ("", "und"):
            matches = bool(words & languages)
        else:
            matches = language in languages or language.split("-")[0] in languages
        if not matches:
            continue
        disposition = stream.get("disposition", {})
        sdh = bool(disposition.get("hearing_impaired")) or "hearing" in words
        rank = _rank(words, forced=bool(disposition.get("forced")), sdh=sdh)
        found.append(((*rank, stream["index"]), stream))
    return sorted(found, key=lambda item: item[0])


def _extract(video: Path, stream: dict, workdir: Path) -> SubtitleSource:
    workdir.mkdir(parents=True, exist_ok=True)
    index = stream["index"]
    # Videos in different folders can share a name.
    digest = hashlib.sha1(str(video.resolve()).encode()).hexdigest()[:8]
    # ASS stays ASS: converting would turn vector drawings into text that the parser could no longer drop.
    fmt = "ass" if stream.get("codec_name") in {"ass", "ssa"} else "srt"
    target = workdir / f"{video.stem[:60]}.{digest}.{index}.{fmt}"
    ffmpeg = os.environ.get("SPANGLISHER_FFMPEG") or "ffmpeg"
    _run(
        [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", f"file:{video}", "-map", f"0:{index}",
         "-c:s", fmt, "-f", fmt, f"file:{target}"],
        EXTRACT_TIMEOUT_S,
    )
    tags = stream.get("tags", {})
    parts = [f"stream {index}", tags.get("language"), stream.get("codec_name"), tags.get("title")]
    return SubtitleSource(target, "embedded", ", ".join(p for p in parts if p))


def _sidecar_source(path: Path) -> SubtitleSource:
    return SubtitleSource(path, "sidecar", path.name)


def _find(video: Path, workdir: Path, languages: set[str], untagged: bool, name: str) -> SubtitleSource:
    sidecars = _sidecars(video, languages, untagged)
    # rank[0] is "no language tag" (often English), rank[1] the forced flag (a few lines only).
    # Look for a proper embedded track before settling for either.
    full = [path for rank, path in sidecars if not rank[0] and not rank[1]]
    if full:
        return _sidecar_source(full[0])
    try:
        streams = _probe(video)
        tracks = _tracks(streams, languages)
        text = [(rank, s) for rank, s in tracks if s.get("codec_name") in TEXT_CODECS]
        if text and not (text[0][0][0] and sidecars):
            return _extract(video, text[0][1], workdir)
    except NoSubtitleError:
        if not sidecars:
            raise
    if sidecars:
        return _sidecar_source(sidecars[0][1])
    images = [s for _, s in tracks if s.get("codec_name") in IMAGE_CODECS]
    only_images = streams and all(s.get("codec_name") in IMAGE_CODECS for s in streams)
    if images or only_images:
        codecs = ", ".join(sorted({s["codec_name"] for s in images or streams}))
        raise NoSubtitleError(
            f"only image-based subtitle tracks ({codecs}); they need OCR. Add a {name} .srt beside the video."
        )
    raise NoSubtitleError(f"no {name} subtitle found beside or inside {video.name}")


def find_spanish_subtitle(video: Path, workdir: Path) -> SubtitleSource:
    """Best Spanish subtitle, preferring Spain Spanish. Raises NoSubtitleError."""
    return _find(Path(video), Path(workdir), _SPANISH, untagged=True, name="Spanish")


def find_english_subtitle(video: Path, workdir: Path) -> SubtitleSource | None:
    try:
        return _find(Path(video), Path(workdir), _ENGLISH, untagged=False, name="English")
    except NoSubtitleError:
        return None
