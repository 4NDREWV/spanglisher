"""The `spanglisher` command. Heavy modules are imported by the commands that need them."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from .config import PROVIDERS, Config

SUBTITLE_SUFFIXES = {".srt", ".vtt", ".ass", ".ssa"}
LEVELS = ("A1", "A1.5", "A2", "B1", "B2")
_SPACY_CHECK = (
    "import lemminflect, spacy; "
    "doc = spacy.load('es_core_news_sm')('Vosotros vais a casa.'); "
    "print(' '.join(t.pos_ for t in doc))"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spanglisher", description="Gloss hard words in Spanish subtitles")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    build = commands.add_parser("build-lexicon", help="build the dictionary from Wiktionary and word counts")
    build.add_argument("--kaikki", type=Path, help="kaikki.org Spanish JSONL (downloaded if not given)")
    build.add_argument("--freq", type=Path, help="word frequency list (downloaded if not given)")
    build.add_argument("--out", type=Path, help="default: lexicon.sqlite in the data folder")

    gloss = commands.add_parser("gloss", help="gloss one subtitle file or video")
    gloss.add_argument("input", type=Path, help="SRT, VTT or ASS file, or a video")
    gloss.add_argument("-o", "--output", type=Path, required=True, help="the glossed .srt to write")
    gloss.add_argument("--level", choices=LEVELS, help="default: A2")
    gloss.add_argument("--help-amount", choices=("less", "default", "more"), help="default: default")
    gloss.add_argument("--provider", choices=PROVIDERS,
                       help="default: the choice made in the web app, else SPANGLISHER_PROVIDER or auto")
    gloss.add_argument("--english", type=Path, help="English subtitle, used as translation context")
    gloss.add_argument("--bundle", type=Path, help="also write the episode bundle as JSON")
    gloss.add_argument("--title", help="show or episode title, told to the LLM")
    gloss.add_argument("--use-learner", action="store_true", help="use your saved level and quiz history")

    serve = commands.add_parser("serve", help="run the web app and companion service")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8080)

    commands.add_parser("doctor", help="check that everything this machine needs works")

    analyze = commands.add_parser("_analyze")  # the child process of the service
    analyze.add_argument("request", type=Path)

    missing = commands.add_parser("_build-lexicon")  # ... and the one that builds a missing dictionary
    missing.add_argument("out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "_analyze":
        from .jobs import analyze_child

        return analyze_child(args.request)
    if args.command == "_build-lexicon":
        return _build_missing_lexicon(args.out)
    try:
        config = Config.from_env()
    except ValueError as error:
        print(f"spanglisher: {error}", file=sys.stderr)
        return 2
    command = {"build-lexicon": _build_lexicon, "gloss": _gloss, "serve": _serve, "doctor": _doctor}
    return command[args.command](args, config)


def _build_lexicon(args: argparse.Namespace, config: Config) -> int:
    from .jobs import module

    out = args.out or config.lexicon_path
    module("lexicon_build").build(out, kaikki=args.kaikki, freq=args.freq, progress=print)
    print(f"Lexicon written to {out}")
    return 0


def _build_missing_lexicon(out: Path) -> int:
    """For `serve`: progress on stderr, which is the server log, and why it failed on stdout."""
    from .jobs import module

    try:
        module("lexicon_build").build_if_missing(
            out, progress=lambda line: print(line, file=sys.stderr, flush=True))
    except Exception as error:  # noqa: BLE001 - the web app shows the line
        traceback.print_exc()
        print(f"{type(error).__name__}: {error}")
        return 1
    return 0


def _gloss(args: argparse.Namespace, config: Config) -> int:
    try:
        return _gloss_file(args, config)
    except Exception as error:  # noqa: BLE001 - one line, not a traceback
        from .jobs import describe_failure

        failure = describe_failure(error)
        hint = " Then run the same command again." if failure.kind == "not_logged_in" else ""
        if failure.kind in ("rate_limited", "unavailable"):
            hint = " Run the same command later; finished parts are not asked for again."
        print(f"spanglisher: {failure.message}{hint}", file=sys.stderr)
        return 1


def _gloss_file(args: argparse.Namespace, config: Config) -> int:
    from .jobs import AnalysisRequest, module, provider_choice, run_analysis, write_atomic
    from .library import parse_name, split_language
    from .models import EpisodeInfo

    started = time.monotonic()
    source = args.input.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"No such file: {args.input}")
    for original in (source, args.english):
        if original and args.output.resolve() == original.resolve():
            print("spanglisher: the output would overwrite an original; choose another name", file=sys.stderr)
            return 2
    is_subtitle = source.suffix.lower() in SUBTITLE_SUFFIXES
    target = args.output.resolve()
    sidecar = target.parent == source.parent and target.name.startswith(f"{source.stem}.")
    if not is_subtitle and sidecar and target.exists() and ".glossed." not in target.name.lower():
        print("spanglisher: the output would overwrite a subtitle that belongs to the video", file=sys.stderr)
        return 2
    name = split_language(source.stem)[0] if is_subtitle else source.stem
    title, series, season, episode = parse_name(name, source.parts[:-1][-2:])
    digest = hashlib.sha1(str(source).encode("utf-8", "surrogateescape")).hexdigest()
    info = EpisodeInfo(
        id=f"cli-{digest[:16]}", title=args.title or title, series=series, season=season, episode=episode
    )
    request = AnalysisRequest(
        episode=info,
        video_path=None if is_subtitle else str(source),
        subtitle_path=str(source) if is_subtitle else None,
        english_path=str(args.english) if args.english else None,
        lexicon_path=str(config.lexicon_path),
        work_dir=str(config.work_dir),
        provider=args.provider or provider_choice(config),
        cache_dir=str(config.work_dir / "cache" / "cli"),
        output_path="",
    )

    def progress(done: int, total: int) -> None:
        print(f"analyzed part {done} of {total}", file=sys.stderr)

    bundle = run_analysis(request, progress)
    lexicon = module("lexicon").Lexicon(config.lexicon_path)
    with tempfile.TemporaryDirectory(prefix="spanglisher-learner-") as scratch:
        if args.use_learner:
            learner = module("learner").Learner(config.learner_path, lexicon)
            if args.level or args.help_amount:
                print("--level and --help-amount are ignored with --use-learner", file=sys.stderr)
        else:
            learner = module("learner").Learner(Path(scratch) / "learner.sqlite", lexicon)
            learner.update_settings(level=args.level or "A2", help=args.help_amount or "default")
        decide = module("decide")
        choices = decide.choose_glosses(bundle, learner)
        text = module("render").render_srt(bundle, choices)
        forecast = decide.forecast(bundle, choices)
        learner.close()
    write_atomic(args.output, text, mkdir=True)
    if args.bundle:
        write_atomic(args.bundle, bundle.model_dump_json(indent=1), mkdir=True)

    analysis = bundle.analysis
    for warning in analysis.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"Wrote {args.output}: {len(choices)} glosses, {forecast['text']}")
    print(
        f"Time: {time.monotonic() - started:.1f} s. Provider: {analysis.provider}. "
        f"Tokens: {analysis.input_tokens} in, {analysis.output_tokens} out."
    )
    return 0


def _serve(args: argparse.Namespace, config: Config) -> int:
    import uvicorn

    from .jobs import LexiconBuilder
    from .service import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per poll otherwise
    app = create_app(config, lexicon_builder=LexiconBuilder(config.lexicon_path))  # if it is missing
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    return 0


# doctor


@dataclasses.dataclass
class Check:
    status: str  # OK, WARN or FAIL
    name: str
    detail: str
    hint: str = ""


def _ok(name: str, detail: str) -> Check:
    return Check("OK", name, detail)


def _warn(name: str, detail: str, hint: str) -> Check:
    return Check("WARN", name, detail, hint)


def _fail(name: str, detail: str, hint: str) -> Check:
    return Check("FAIL", name, detail, hint)


def _run(command: list[str], timeout: float) -> tuple[int, str]:
    """(exit code, last line of output). Runs in an empty folder: codex reads AGENTS.md from its parents."""
    with tempfile.TemporaryDirectory(prefix="spanglisher-doctor-") as empty:
        try:
            done = subprocess.run(
                command, check=False, cwd=empty, capture_output=True, text=True, errors="replace",
                stdin=subprocess.DEVNULL, timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return 1, str(error)
    lines = (done.stdout if done.returncode == 0 else done.stderr or done.stdout).strip().splitlines()
    return done.returncode, lines[-1] if lines else ""


def check_platform(config: Config) -> list[Check]:
    return [_ok("platform", f"{platform.machine()}, {os.sysconf('SC_PAGE_SIZE')}-byte memory pages")]


def check_data(config: Config) -> list[Check]:
    hint = "set SPANGLISHER_DATA to a folder this user can write (check user: in compose.yaml)"
    try:
        config.data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=config.data_dir):
            pass
    except OSError as error:
        return [_fail("data folder", f"{config.data_dir}: {error.strerror}", hint)]
    return [_ok("data folder", str(config.data_dir))]


def check_lexicon(config: Config) -> list[Check]:
    hint = "`serve` builds it by itself; or run `spanglisher build-lexicon` (downloads about 120 MB once)"
    if not config.lexicon_path.is_file():
        return [_fail("lexicon", f"missing at {config.lexicon_path}", hint)]
    try:
        from .jobs import module

        found = module("lexicon").Lexicon(config.lexicon_path).forms("vais")
    except Exception as error:  # noqa: BLE001 - reported as a failed check
        return [_fail("lexicon", f"cannot read {config.lexicon_path}: {error}", hint)]
    if not found:
        return [_fail("lexicon", "it does not know the word 'vais'", hint)]
    return [_ok("lexicon", str(config.lexicon_path))]


def check_spacy(config: Config) -> list[Check]:
    # A child process: a library that cannot cope with 16 KB pages crashes instead of raising.
    if importlib.util.find_spec("spacy") is None:
        return [_fail("spaCy", "not installed", "install the project's dependencies")]
    code, output = _run([sys.executable, "-c", _SPACY_CHECK], 180)
    if code != 0:
        detail = f"crashed with signal {-code}" if code < 0 else output
        hint = "install the es_core_news_sm model; a crash means a wheel not built for this page size"
        return [_fail("spaCy", detail, hint)]
    return [_ok("spaCy", f"es_core_news_sm tags a sentence ({output})")]


def check_ffmpeg(config: Config) -> list[Check]:
    checks = []
    for tool, variable in (("ffmpeg", "SPANGLISHER_FFMPEG"), ("ffprobe", "SPANGLISHER_FFPROBE")):
        binary = os.environ.get(variable) or tool
        code, output = _run([binary, "-version"], 30) if shutil.which(binary) else (1, "not found")
        if code != 0:
            checks.append(_fail(tool, f"{binary}: {output}", f"install ffmpeg or set {variable}"))
        else:
            checks.append(_ok(tool, shutil.which(binary) or binary))
    return checks


def check_codex(config: Config) -> list[Check]:
    from .jobs import module, provider_choice

    choice = provider_choice(config)
    if choice in ("claude", "dictionary"):
        return [_ok("codex", f"not used ({choice} is chosen)")]
    binary = shutil.which(config.codex_bin or "codex")
    without = "without it there is no English and glosses come from the dictionary"
    if not binary:
        return [_warn("codex", "the Codex CLI was not found", f"install it; {without}")]
    code, version = _run([os.path.abspath(binary), "--version"], 30)
    if code != 0:
        return [_warn("codex", f"{binary} does not run: {version}", without)]
    try:
        ready, reason = module("llm").CodexProvider().available()
    except Exception as error:  # noqa: BLE001 - reported as a failed check
        ready, reason = False, str(error)
    if not ready:
        return [_warn("codex", reason, f"sign in under Settings in the web app; {without}")]
    return [_ok("codex", f"{version}, logged in")]


def check_claude(config: Config) -> list[Check]:
    """Claude is optional: looked at only when it is installed or chosen."""
    from .jobs import module, provider_choice

    choice = provider_choice(config)
    binary = shutil.which(config.claude_bin or "claude")
    if choice == "dictionary" or (not binary and choice != "claude"):
        return []
    if not binary:
        return [_warn("claude", "Claude Code was not found", "build the image with WITH_CLAUDE=1")]
    code, version = _run([os.path.abspath(binary), "--version"], 60)  # would crash on a bad page size
    if code != 0:
        return [_warn("claude", f"{binary} does not run: {version or code}", "choose Codex in the web app")]
    try:
        ready, reason = module("llm").ClaudeProvider().available()
    except Exception as error:  # noqa: BLE001 - reported as a failed check
        ready, reason = False, str(error)
    if not ready:
        return [_warn("claude", reason, "needed only if you want to use Claude")]
    return [_ok("claude", f"{version}, logged in")]


def check_jellyfin(config: Config) -> list[Check]:
    from .connection import effective_settings

    settings = effective_settings(config)  # what the service uses: saved in the web app, or the variables
    if settings is None:
        hint = "connect it under Settings in the web app, to follow the TV"
        return [_warn("Jellyfin", "not configured", hint)]
    from .jellyfin import JellyfinAuthError, JellyfinClient, JellyfinError, JellyfinUnreachable
    from .library import JellyfinLibrary

    client = None
    try:
        client = JellyfinClient(settings.url, settings.api_key)
        user = client.resolve_user(settings.user)
        library = JellyfinLibrary(client, path_map=config.path_map, media_dir=config.media_dir,
                                  user_name=settings.user)
        items = library.episodes()
    except JellyfinUnreachable as error:
        return [_warn("Jellyfin", str(error), "check JELLYFIN_URL and that the server is running")]
    except JellyfinAuthError as error:
        return [_fail("Jellyfin", str(error), "create a key under Dashboard > API Keys")]
    except JellyfinError as error:
        return [_fail("Jellyfin", str(error), "check JELLYFIN_URL and JELLYFIN_USER")]
    finally:
        if client:
            client.close()
    checks = [_ok("Jellyfin", f"{client.url}, user {user.name}, {len(items)} episodes and movies")]
    sample = items[:50]
    missing = [i for i in sample if not i.video_path.is_file()]
    if missing:
        detail = (
            f"{len(missing)} of {len(sample)} videos are not where expected, "
            f"e.g. {missing[0].source_path} > {missing[0].video_path}"
        )
        hint = "check MEDIA_DIR, or set JELLYFIN_MEDIA_PATH (SPANGLISHER_PATH_MAP) to Jellyfin's name for it"
        check = _fail if len(missing) == len(sample) else _warn
        checks.append(check("video paths", detail, hint))
    return checks


def check_media(config: Config) -> list[Check]:
    if not config.media_roots:
        need = "SPANGLISHER_PATH_MAP or SPANGLISHER_MEDIA" if config.jellyfin_configured else "SPANGLISHER_MEDIA"
        detail = "none set, so no subtitle can be put beside a video"
        return [_fail("media folder", detail, f"set {need} (JELLYFIN_URL uses a path map)")]
    checks = []
    for root in config.media_roots:
        if not root.is_dir():
            checks.append(_fail("media folder", f"{root} does not exist", "mount the media folder there"))
            continue
        try:
            with tempfile.TemporaryFile(dir=root):
                pass
        except OSError as error:
            hint = f"glossed files will go to {config.out_dir}; give the container user write access"
            checks.append(_warn("media folder", f"{root} is not writable ({error.strerror})", hint))
            continue
        checks.append(_ok("media folder", f"{root} is writable"))
    return checks


CHECKS: tuple[Callable[[Config], list[Check]], ...] = (
    check_platform,
    check_data,
    check_lexicon,
    check_spacy,
    check_ffmpeg,
    check_codex,
    check_claude,
    check_jellyfin,
    check_media,
)


def _doctor(args: argparse.Namespace, config: Config) -> int:
    failed = False
    for check in CHECKS:
        try:
            results = check(config)
        except Exception as error:  # noqa: BLE001 - one broken check must not hide the others
            results = [_fail(check.__name__.removeprefix("check_"), str(error), "this is a bug")]
        for result in results:
            failed = failed or result.status == "FAIL"
            print(f"{result.status:4}  {result.name}: {result.detail}", flush=True)
            if result.hint:
                print(f"      {result.hint}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
