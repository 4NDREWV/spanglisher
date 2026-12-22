"""Settings of the running service, read from environment variables. Nothing here imports heavy modules."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

PROVIDERS = ("auto", "codex", "claude", "dictionary")


def parse_path_map(text: str) -> tuple[tuple[str, str], ...]:
    """`/jellyfin/path=/container/path`, comma separated, longest Jellyfin path first.

    Jellyfin paths may use backslashes (a Windows server); they are compared with forward slashes.
    """
    pairs: list[tuple[str, str]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        source, separator, target = part.partition("=")
        source = source.strip().replace("\\", "/")
        target = target.strip()
        if not separator or not source or not target:
            raise ValueError(f"SPANGLISHER_PATH_MAP entry {part!r} is not of the form /jellyfin/path=/local/path")
        if not Path(target).is_absolute():
            raise ValueError(f"SPANGLISHER_PATH_MAP target {target!r} must be an absolute path")
        pairs.append((source.rstrip("/") or "/", str(Path(target))))
    return tuple(sorted(pairs, key=lambda pair: len(pair[0]), reverse=True))


def parse_parallel(text: str | None, name: str = "SPANGLISHER_CODEX_PARALLEL", default: int = 4) -> int:
    """How many runs of an LLM tool at a time, 1 to 8, from the variable `name`."""
    value = (text or "").strip() or str(default)
    if not re.fullmatch("[1-8]", value):
        raise ValueError(f"{name} must be a number from 1 to 8, not {value!r}")
    return int(value)


@dataclass(frozen=True)
class Config:
    data_dir: Path
    media_dir: Path | None = None
    jellyfin_url: str | None = None
    jellyfin_api_key: str | None = field(default=None, repr=False)
    jellyfin_user: str | None = None
    path_map: tuple[tuple[str, str], ...] = ()
    provider: str = "auto"
    codex_bin: str | None = None
    codex_model: str | None = None
    codex_effort: str | None = None
    codex_parallel: int = 4
    codex_home: Path | None = None
    claude_bin: str | None = None
    claude_parallel: int = 2
    hosts: tuple[str, ...] = ()  # names the web app may be opened with, besides the local ones

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        env = os.environ if env is None else env

        def get(name: str) -> str | None:
            # docker compose sets unused variables to the empty string
            return (env.get(name) or "").strip() or None

        def path(name: str) -> Path | None:
            value = get(name)
            return Path(value).expanduser().absolute() if value else None

        provider = (get("SPANGLISHER_PROVIDER") or "auto").lower()
        if provider not in PROVIDERS:
            raise ValueError(f"SPANGLISHER_PROVIDER must be one of {', '.join(PROVIDERS)}, not {provider!r}")
        url = get("JELLYFIN_URL")
        if url and "://" not in url:
            url = f"http://{url}"
        return cls(
            data_dir=path("SPANGLISHER_DATA") or Path("data").absolute(),
            media_dir=path("SPANGLISHER_MEDIA"),
            jellyfin_url=url.rstrip("/") if url else None,
            jellyfin_api_key=get("JELLYFIN_API_KEY"),
            jellyfin_user=get("JELLYFIN_USER"),
            path_map=parse_path_map(get("SPANGLISHER_PATH_MAP") or ""),
            provider=provider,
            codex_bin=get("SPANGLISHER_CODEX_BIN"),
            codex_model=get("SPANGLISHER_CODEX_MODEL"),
            codex_effort=get("SPANGLISHER_CODEX_EFFORT"),
            codex_parallel=parse_parallel(get("SPANGLISHER_CODEX_PARALLEL")),
            codex_home=path("CODEX_HOME"),
            claude_bin=get("SPANGLISHER_CLAUDE_BIN"),
            claude_parallel=parse_parallel(get("SPANGLISHER_CLAUDE_PARALLEL"), "SPANGLISHER_CLAUDE_PARALLEL", 2),
            hosts=tuple(
                name.rstrip(".") for part in (get("SPANGLISHER_HOSTS") or "").split(",")
                # urlsplit lowercases, and drops a scheme or port pasted along with the name
                if (name := urlsplit(part.strip() if "//" in part else f"//{part.strip()}").hostname)
            ),
        )

    @property
    def jellyfin_configured(self) -> bool:
        return bool(self.jellyfin_url and self.jellyfin_api_key)

    @property
    def media_roots(self) -> tuple[Path, ...]:
        """Folders the service may write into: the local side of the path map, and SPANGLISHER_MEDIA."""
        roots = [Path(target) for _, target in self.path_map]
        if self.media_dir:
            roots.append(self.media_dir)
        return tuple(dict.fromkeys(roots))

    @property
    def lexicon_path(self) -> Path:
        return self.data_dir / "lexicon.sqlite"

    @property
    def learner_path(self) -> Path:
        return self.data_dir / "learner.sqlite"

    @property
    def bundles_dir(self) -> Path:
        return self.data_dir / "bundles"

    @property
    def glossary_dir(self) -> Path:
        return self.data_dir / "glossaries"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    @property
    def out_dir(self) -> Path:
        """Glossed subtitles go here when the video's folder cannot be written."""
        return self.work_dir / "out"

    @property
    def jellyfin_path(self) -> Path:
        """The Jellyfin connection made in the web app. It holds the API key: mode 0600."""
        return self.data_dir / "jellyfin.json"

    @property
    def llm_path(self) -> Path:
        """The provider chosen in the web app; it wins over SPANGLISHER_PROVIDER."""
        return self.data_dir / "llm.json"

    @property
    def jobs_path(self) -> Path:
        return self.data_dir / "jobs.json"
