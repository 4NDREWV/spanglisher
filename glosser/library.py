"""Where episodes come from: a Jellyfin server, or a folder of files."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .jellyfin import Item, JellyfinClient, JellyfinError
from .models import EpisodeInfo

log = logging.getLogger(__name__)

VIDEO_SUFFIXES = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".webm"}
GLOSSED_SUFFIX = ".Glossed.es.srt"

NOT_UNDER_MEDIA = "Jellyfin's files were not found under the media folder. Check MEDIA_DIR."
_PATHS_CHECKED = 200  # files looked for, to learn where Jellyfin's paths are here

_SPAIN_TAGS = {"es-es", "castellano"}
_SPANISH_TAGS = {"es", "spa", "esp", "spanish", "español", "espanol"}
_LATAM_TAGS = {"es-419", "es-mx", "es-us", "es-ar", "es-co", "es-cl", "latino"}
_OTHER_TAGS = {
    "en", "eng", "en-us", "en-gb", "english", "fr", "fre", "fra", "de", "ger", "deu", "it", "ita",
    "pt", "por", "pt-br", "pt-pt", "ca", "cat", "eu", "eus", "baq", "gl", "glg", "nl", "dut", "nld",
    "sv", "swe", "da", "dan", "no", "nor", "nb", "nob", "fi", "fin", "pl", "pol", "ru", "rus", "uk",
    "ukr", "ar", "ara", "he", "heb", "tr", "tur", "el", "gre", "ell", "cs", "cze", "ces", "hu", "hun",
    "ro", "rum", "ron", "ja", "jpn", "ko", "kor", "zh", "chi", "zho",
}
_FLAG_TAGS = {"forced", "forzado", "forzados", "sdh", "hi", "cc", "default", "full"}

_EPISODE = re.compile(r"(?i)(?<![a-z0-9])s(\d{1,2})[ ._-]*e(\d{1,3})(?!\d)")
_EPISODE_X = re.compile(r"(?<![0-9a-zA-Z])(\d{1,2})x(\d{2,3})(?![0-9a-zA-Z])")
_SEASON_FOLDER = re.compile(r"(?i)(season|temporada|specials|s)\s*\d*")
_RELEASE_TAGS = re.compile(
    r"(?i)[ ._\[(-]*\b(480p|576p|720p|1080p|2160p|web-?dl|web-?rip|web|bluray|blu-ray|bdrip|brrip|hdtv|"
    r"dvdrip|remux|x26[45]|h\.?26[45]|hevc|xvid|aac|ac3|ddp?5\.1)\b.*$"
)


@dataclass(frozen=True)
class LibraryEpisode:
    id: str
    title: str
    series: str | None = None
    season: int | None = None
    episode: int | None = None
    video_path: Path | None = None  # as this process sees it
    subtitle_path: Path | None = None  # a Spanish subtitle that has no video
    source_path: str | None = None  # as the library reports it
    played: bool = False

    def info(self) -> EpisodeInfo:
        return EpisodeInfo(
            id=self.id, title=self.title, series=self.series, season=self.season, episode=self.episode
        )


class Library(Protocol):
    media_roots: tuple[Path, ...]  # the only folders the service may write into

    def episodes(self) -> list[LibraryEpisode]: ...

    def episode(self, episode_id: str) -> LibraryEpisode | None: ...

    def peek(self, episode_id: str) -> LibraryEpisode | None:
        """`episode` for a caller that must not be kept waiting."""

    def video_path(self, episode_id: str) -> Path | None: ...

    def refresh(self, episode_id: str) -> None:
        """Look at this episode's files again."""

    def subtitle_written(self, episode_id: str) -> None:
        """A glossed subtitle appeared beside the video. Raises JellyfinError."""


def readable(text: str) -> str:
    """File names that are not valid UTF-8 cannot go into JSON as they are."""
    return text.encode("utf-8", "replace").decode("utf-8")


def inside(path: Path, roots: Iterable[Path]) -> bool:
    """True when `path`, with every symlink followed, lies within one of `roots`."""
    real = Path(os.path.realpath(path))
    return any(real.is_relative_to(os.path.realpath(root)) for root in roots)


def split_language(stem: str) -> tuple[str, str]:
    """A subtitle stem as (name, language tag): "Ep.es.forced" > ("Ep", "es"); "" when untagged."""
    parts = stem.split(".")
    language = ""
    while len(parts) > 1:
        tag = parts[-1].lower().replace("_", "-")
        if tag in _SPAIN_TAGS | _SPANISH_TAGS | _LATAM_TAGS | _OTHER_TAGS:
            language = language or tag
        elif tag not in _FLAG_TAGS:
            break
        parts.pop()
    return ".".join(parts), language


def glossed_target(episode: LibraryEpisode) -> Path:
    """Where the glossed subtitle belongs: beside the video, or beside the lone subtitle."""
    if episode.video_path is not None:
        from .media import glossed_path

        return glossed_path(episode.video_path)
    assert episode.subtitle_path is not None
    name, _ = split_language(episode.subtitle_path.stem)
    return episode.subtitle_path.with_name(f"{name}{GLOSSED_SUFFIX}")


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[._]", " ", text).split()).strip(" -–—[]()")


def parse_name(stem: str, folders: tuple[str, ...] = ()) -> tuple[str, str | None, int | None, int | None]:
    """(title, series, season, episode) from a file name such as "Show.S01E02.The.Title.1080p"."""
    match = _EPISODE.search(stem) or _EPISODE_X.search(stem)
    if not match:
        return _clean(_RELEASE_TAGS.sub("", stem)) or stem, None, None, None
    season, episode = int(match[1]), int(match[2])
    series = _clean(stem[: match.start()]) or next(
        (_clean(f) for f in reversed(folders) if not _SEASON_FOLDER.fullmatch(f)), None
    )
    title = _clean(_RELEASE_TAGS.sub("", stem[match.end() :])) or f"Episode {episode}"
    return title, series, season, episode


def _order(episode: LibraryEpisode) -> tuple:
    return (
        (episode.series or episode.title).casefold(),
        episode.season or 0,
        episode.episode or 0,
        episode.title.casefold(),
    )


class FolderLibrary:
    """Videos under one folder, plus Spanish .srt files that have no video. Nothing is ever played here."""

    def __init__(self, root: Path | None, *, cache_seconds: float = 5.0,
                 clock: Callable[[], float] = time.monotonic):
        self.root = Path(root) if root else None
        self.media_roots = (self.root,) if self.root else ()
        self.cache_seconds = cache_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: list[LibraryEpisode] | None = None
        self._loaded = 0.0

    def episodes(self) -> list[LibraryEpisode]:
        with self._lock:
            if self._cache is None or self._clock() - self._loaded >= self.cache_seconds:
                self._cache = sorted(self._scan(), key=_order)
                self._loaded = self._clock()
            return list(self._cache)

    def episode(self, episode_id: str) -> LibraryEpisode | None:
        return next((e for e in self.episodes() if e.id == episode_id), None)

    def peek(self, episode_id: str) -> LibraryEpisode | None:
        return self.episode(episode_id)

    def video_path(self, episode_id: str) -> Path | None:
        episode = self.episode(episode_id)
        return episode.video_path if episode else None

    def refresh(self, episode_id: str) -> None:
        with self._lock:
            self._cache = None

    def subtitle_written(self, episode_id: str) -> None:
        pass

    def _scan(self) -> list[LibraryEpisode]:
        root = self.root
        if root is None or not root.is_dir():
            return []
        found: list[LibraryEpisode] = []
        for folder, subfolders, files in os.walk(root):  # does not descend into symlinked folders
            subfolders[:] = sorted(f for f in subfolders if not f.startswith("."))
            here = Path(folder)
            names = sorted(f for f in files if not f.startswith("."))
            videos = [here / f for f in names if Path(f).suffix.lower() in VIDEO_SUFFIXES]
            for video in videos:
                if video.is_file() and inside(video, (root,)):
                    found.append(self._episode(video, video.stem, video=video))
            # Subtitles without a video: keep the best Spanish one for each name.
            best: dict[str, tuple[tuple, Path, str]] = {}
            for file in names:
                path = here / file
                if path.suffix.lower() != ".srt" or file.lower().endswith(GLOSSED_SUFFIX.lower()):
                    continue
                if any(path.stem == v.stem or path.stem.startswith(f"{v.stem}.") for v in videos):
                    continue
                name, language = split_language(path.stem)
                if language in _OTHER_TAGS or not path.is_file() or not inside(path, (root,)):
                    continue
                rank = (language in _LATAM_TAGS, language not in _SPAIN_TAGS, not language, file)
                if name not in best or rank < best[name][0]:
                    best[name] = (rank, path, name)
            found += [self._episode(path, name, subtitle=path) for _, path, name in best.values()]
        return found

    def _episode(self, path: Path, name: str, *, video: Path | None = None,
                 subtitle: Path | None = None) -> LibraryEpisode:
        assert self.root is not None
        relative = path.relative_to(self.root)
        digest = hashlib.sha1(relative.as_posix().encode("utf-8", "surrogateescape")).hexdigest()
        title, series, season, episode = parse_name(name, relative.parts[:-1])
        return LibraryEpisode(
            id=f"f{digest[:16]}", title=readable(title), series=series and readable(series), season=season,
            episode=episode, video_path=video, subtitle_path=subtitle, source_path=readable(str(path)),
        )


def map_path(path: str, path_map: Iterable[tuple[str, str]]) -> Path:
    """A Jellyfin path as this container sees it. `path_map` is sorted longest prefix first."""
    normalized = path.replace("\\", "/")
    for source, target in path_map:
        if normalized == source or normalized.startswith(f"{source.rstrip('/')}/"):
            rest = normalized[len(source) :].lstrip("/")
            return Path(target) / rest if rest else Path(target)
    return Path(path)


def jellyfin_folder(path: str, root: Path) -> str | None:
    """Jellyfin's name for the folder `root`, judging by one of its files: what is left of `path` once the
    longest end that is a file under `root` is taken off."""
    parts = path.replace("\\", "/").split("/")
    if ".." in parts:
        return None
    for cut in range(1, len(parts)):
        if parts[cut] and os.path.isfile(root / "/".join(parts[cut:])):
            return "/".join(parts[:cut]) or "/"
    return None


class JellyfinLibrary:
    def __init__(
        self,
        client: JellyfinClient,
        *,
        path_map: tuple[tuple[str, str], ...] = (),
        media_roots: tuple[Path, ...] = (),
        media_dir: Path | None = None,
        user_name: str | None = None,
        cache_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.client = client
        self.path_map = path_map
        self.media_roots = media_roots
        self.media_dir = media_dir  # where Jellyfin's folder is looked for when the path map misses
        # whether the files are where expected (None: not known), and what to tell the user about it
        self.media: tuple[bool | None, str | None] = (None, None)
        self.user_name = user_name
        self.cache_seconds = cache_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._user_id: str | None = None
        self._cache: dict[str, LibraryEpisode] | None = None
        self._loaded = float("-inf")
        self._reload_lock = threading.Lock()
        self._reload: threading.Thread | None = None

    def _load(self, max_age: float) -> dict[str, LibraryEpisode]:
        with self._lock:
            if self._cache is not None and self._clock() - self._loaded < max_age:
                return self._cache
            try:
                if self._user_id is None:
                    self._user_id = self.client.resolve_user(self.user_name).id
                items = self.client.items(self._user_id)
            except JellyfinError as error:
                if self._cache is None:
                    raise
                log.warning("keeping the previous episode list: %s", error)
                self._loaded = self._clock()
                return self._cache
            locate = self._locator(sorted(item.path for item in items if item.path))
            episodes = [self._episode(item, locate) for item in items if item.path]
            self._cache = {e.id: e for e in sorted(episodes, key=_order)}
            self._loaded = self._clock()
            return self._cache

    def _locator(self, paths: list[str]) -> Callable[[str], Path]:
        """Where a Jellyfin path is here: by the path map, else under the media folder, found by looking."""
        sample = paths[:: max(1, len(paths) // _PATHS_CHECKED)][:_PATHS_CHECKED]  # spread over the folders
        folders: Counter[str] = Counter()
        if self.media_dir:
            for path in sample:
                if not os.path.isfile(map_path(path, self.path_map)) and (
                        folder := jellyfin_folder(path, self.media_dir)):
                    folders[folder] += 1
        found = [((folder, str(self.media_dir)),) for folder, _ in folders.most_common()]

        def locate(path: str) -> Path:
            mapped = map_path(path, self.path_map)
            if not found or os.path.isfile(mapped):
                return mapped
            candidates = (map_path(path, pair) for pair in found)
            return next((c for c in candidates if os.path.isfile(c)), mapped)

        missing = sum(not os.path.isfile(locate(path)) for path in sample)
        if not sample:
            self.media = (None, "Jellyfin lists no videos yet.")
        elif missing == len(sample):
            self.media = (False, NOT_UNDER_MEDIA)
        else:
            detail = f"{missing} of {len(sample)} videos checked were not found under the media folder."
            self.media = (True, detail if missing else None)
        return locate

    def _episode(self, item: Item, locate: Callable[[str], Path]) -> LibraryEpisode:
        assert item.path is not None
        return LibraryEpisode(
            id=item.id,
            title=item.name,
            series=item.series,
            season=item.season,
            episode=item.episode,
            video_path=locate(item.path),
            source_path=item.path,
            played=item.played,
        )

    def episodes(self) -> list[LibraryEpisode]:
        return list(self._load(self.cache_seconds).values())

    def episode(self, episode_id: str) -> LibraryEpisode | None:
        found = self._load(self.cache_seconds).get(episode_id)
        # a new item (the one now playing, say) may be newer than the list
        return found or self._load(min(5.0, self.cache_seconds)).get(episode_id)

    def peek(self, episode_id: str, wait_s: float = 0.2) -> LibraryEpisode | None:
        """From the cache. A reload that takes long goes on without the caller."""
        cache = self._cache
        if cache and episode_id in cache and self._clock() - self._loaded < self.cache_seconds:
            return cache[episode_id]
        with self._reload_lock:
            if self._reload is None or not self._reload.is_alive():
                self._reload = threading.Thread(target=self._reload_for, args=(episode_id,), daemon=True)
                self._reload.start()
            pending = self._reload
        pending.join(wait_s)
        return (self._cache or {}).get(episode_id)

    def _reload_for(self, episode_id: str) -> None:
        try:
            self.episode(episode_id)
        except JellyfinError as error:
            log.warning("cannot read the episode list: %s", error)

    def video_path(self, episode_id: str) -> Path | None:
        episode = self.episode(episode_id)
        return episode.video_path if episode else None

    def refresh(self, episode_id: str) -> None:
        with self._lock:
            self._loaded = float("-inf")

    def subtitle_written(self, episode_id: str) -> None:
        self.client.refresh_item(episode_id)
