# Architecture and module contracts

Product design: `../Spanish subtitle glosser and companion app.md`. Types: `spanglisher/models.py`.
The target is Spain Spanish (`es-ES`): `vosotros` forms are ordinary, `vos` forms are not used.

## Data flow

`subs/media` (cues) > `nlp` (tokens, units) > `llm` (English, glosses, spans) > `bundle.json` (same for every user)
> `learner` + `decide` (what to gloss) > `render` (glossed .srt) and `service` (phone app).

## Decisions

- **Lemma authority is Wiktionary, not spaCy.** `es_core_news_sm` mis-lemmatizes colloquial and `vosotros` verbs
  (`dábamos` > `dábir`, `vais` > noun-like junk). spaCy only supplies a part-of-speech vote in context.
  The lexicon's `forms` table supplies lemma and morphology; spaCy is used alone only for unknown words.
- **Logistic scale `s` starts at 0.3**, not the design doc's 0.7 to 1.0, which would gloss words a B2 learner knows.
- **Alignment uses exact substrings.** The LLM returns the English substring for each unit; code locates it in the
  English line and drops the link if it is not there.
- **Codex uses the ChatGPT plan login.** A call takes about a minute, so an episode's windows are asked for in
  parallel (`SPANGLISHER_CODEX_PARALLEL`, default 4) and applied in window order. All jobs share that many slot lock
  files in `CODEX_HOME`, which bounds the users of one `auth.json`. The first call of an episode runs alone, so that
  a token refresh happens once. The model is `gpt-6.2-sol`; if Codex rejects the configured model, it chooses one
  itself. Without a login, ingest still works in `dictionary` mode (no English line).
- **Claude is an optional second provider**, through the unmodified `claude` CLI and the owner's own subscription
  (`claude -p`, no tools, API keys and cloud variables removed, API-key logins refused like Codex's). The app never
  starts a Claude login, takes a code or reads its credentials: Anthropic's terms do not allow an app to relay them.
  The owner runs `docker exec -it spanglisher claude auth login`.
- **Which engine**: `auto` is Codex when logged in, else Claude, else the dictionary. A choice made in the web app is
  kept in `llm.json`, wins over `SPANGLISHER_PROVIDER` and applies to the next job.
- **Codex sign-in from the web app** runs `codex login --device-auth`. The web app has no password, so the API gives
  out only the sign-in address (accepted only on `https://auth.openai.com`) and the one-time code; neither is logged.
- **Jellyfin is connected from the web app** (`connection.py`), by Quick Connect or a pasted API key; `JELLYFIN_*`
  are optional, and a connection made in the web app (`jellyfin.json`, mode 0600) wins over them. Quick Connect is
  used once: the approving user must be an administrator, an API key named `Spanglisher` is made with the session, the
  session is ended, and that user is followed. The web app has no password, so the API never gives out a key, token
  or secret, a saved or environment key is only sent to the address it already has (another address needs a new key
  or pairing), and redirects are not followed. A change is applied without a restart: the client, library, playback
  monitor and checks are rebuilt, and the old client closes after its last request.
- **Jellyfin's paths are found, not configured.** A file that the path map does not lead to is looked for under
  `SPANGLISHER_MEDIA` by the longest end of its Jellyfin path that is a file there. Files are written only inside the
  media folders, as before.
- **`serve` builds a missing dictionary** in a child process (`spanglisher _build-lexicon`), one build at a time under a
  file lock, then deletes the downloads. Until then endpoints that need it answer 503; the settings work without it.
  A failed build is tried again after 10 minutes and at the next start.
- **The server owns the learner model** and renders the subtitles. ELELex is not used (non-commercial, optional).
- Originals are never modified. The only file written beside a video is `<video stem>.Glossed.es.srt`.

## Module interfaces

```python
# subs.py
def parse(text: str, fmt: str) -> list[Cue]            # fmt: srt | vtt | ass; cleaned, sound cues removed, empty cues dropped
def load(path: Path) -> list[Cue]                      # detects encoding (utf-8-sig, utf-8, cp1252) and format
def to_srt(cues: list[Cue]) -> str
def wrap(text: str, width: int = 42) -> str            # balanced re-wrap; never splits inside [...] if it fits a line

# media.py  (ffprobe/ffmpeg from PATH, or SPANGLISHER_FFMPEG / SPANGLISHER_FFPROBE)
def find_spanish_subtitle(video: Path, workdir: Path) -> SubtitleSource   # sidecar first, then embedded text track
def glossed_path(video: Path) -> Path                  # "<stem>.Glossed.es.srt"
class NoSubtitleError(Exception)                       # message says why, e.g. image-based track needs OCR

# lexicon.py  (read-only SQLite, thread-safe)
@dataclass(frozen=True)
class FormEntry: form: str; lemma: str; pos: str; morph: Morph; irregular: bool; rare: bool
@dataclass(frozen=True)
class Sense: gloss: str; tags: tuple[str, ...]
class Lexicon:
    def __init__(self, path: Path)
    def forms(self, form: str) -> list[FormEntry]      # case-insensitive, most frequent lemma first
    def senses(self, lemma: str, pos: str | None = None) -> list[Sense]
    def zipf(self, surface: str) -> float              # surface form, 0.0 if unknown
    def lemma_zipf(self, lemma: str, pos: str | None = None) -> float
    def zipf_at_rank(self, rank: int) -> float         # lemma frequency list; sets theta
    def sample_lemmas(self, zipf_lo: float, zipf_hi: float, pos: str | None, limit: int, seed: int) -> list[tuple[str, str, float]]
    def phrases(self) -> dict[str, str]                # "echar de menos" -> "to miss"
    def is_false_friend(self, lemma: str) -> bool

# nlp.py / difficulty.py
class Analyzer:
    def __init__(self, lexicon: Lexicon)
    def analyze(self, cues: list[Cue]) -> tuple[list[BundleCue], list[Unit]]
        # every word is covered by exactly one unit; skipped ones carry skip_reason; phrases win over words
def inflect_gloss(sense: str, unit: Unit) -> str       # difficulty-free helper in inflect.py: "to come" + Fut > "will come"
def dictionary_gloss(lexicon: Lexicon, unit: Unit) -> str   # inflect.py; best sense, 1 to 3 words, inflected

# llm.py
class GlossProvider(Protocol):
    name: str
    parallel: int = 1                                  # complete() calls that may run at once, from threads
    def available(self) -> tuple[bool, str]            # reason when not available
    def complete(self, prompt: str, schema: dict) -> LLMResult   # .data, .input_tokens, .output_tokens; raises LLMError
    def stop(self, *, kill: bool = False) -> None      # start no more calls; kill also ends the running ones
class CodexProvider(GlossProvider); class ClaudeProvider(GlossProvider)
class CodexLogin:                                      # one device-code sign-in at a time
    def start(self) -> None; def cancel(self) -> None; def close(self) -> None; def status(self) -> dict | None

# pipeline.py
def analyze_episode(cues, info: EpisodeInfo, lexicon, provider: GlossProvider | None, *, series_glossary=None,
                    english_context: list[Cue] | None = None, progress: Callable[[int, int], None] | None = None) -> Bundle

# learner.py  (SQLite, thread-safe)
class Learner:
    def __init__(self, path: Path, lexicon: Lexicon)
    settings: Settings (property); def update_settings(self, **changes) -> Settings
    theta: float (property)
    def p_known(self, unit: Unit) -> float
    def p_form_known(self, unit: Unit) -> float
    def is_graduated(self, key: str) -> bool
    def record_tap(self, episode_id: str, unit: Unit, action: Literal["knew","didnt_know","review","stop","reset"]) -> None
    def record_answer(self, unit_key: str, *, correct: bool, kind: Literal["post","warmup","placement"], z_eff: float, form_key: str | None, episode_id: str | None, day: date | None = None) -> None
    def record_exposures(self, episode_id: str, units: Iterable[Unit]) -> None   # idempotent per episode
    def export(self) -> dict

# decide.py / render.py
def choose_glosses(bundle: Bundle, learner: Learner, max_per_line: int = 2) -> dict[str, GlossChoice]   # by unit id
def forecast(bundle, choices) -> dict                  # {"glosses", "lines", "lines_per_gloss", "text"}
def render_srt(bundle: Bundle, choices: dict[str, GlossChoice]) -> str

# quiz.py
def build_quiz(bundle, learner, lexicon, kind: "post"|"warmup") -> dict       # persisted by quiz id in the learner db
def grade_quiz(quiz_id, answers, learner) -> dict      # {"score", "total", "moved": [...]}
def build_placement(learner, lexicon) -> dict; def grade_placement(quiz_id, answers, learner) -> dict

# connection.py
class JellyfinSetup:                                   # the connection in use; status(), save(), forget(),
                                                       # pair(url), cancel_pairing(), close()

# jellyfin.py, library.py, sync.py, probe.py, jobs.py, service.py, config.py, cli.py
```

## HTTP API (JSON, no login, home network only)

| Method and path | Body or query | Returns |
| --- | --- | --- |
| GET `/api/health` | | `{ok, lexicon, lexicon_status: "ready\|building\|missing\|failed", lexicon_error, codex: {available, reason}, jellyfin: {configured, connected, reason}}` |
| GET `/api/llm` | | `{choice: "auto\|codex\|claude\|dictionary", active: "codex\|claude"\|null, codex: {installed, logged_in, checking, reason, login}, claude: {installed, logged_in, checking, reason, command}}`; `login` is null or `{state: "starting\|waiting\|done\|failed", url, code, expires_in_s, error}` |
| PUT `/api/llm` | `{choice}` | as GET `/api/llm`; 422 for another value |
| POST, DELETE `/api/llm/codex/login` | | as GET `/api/llm`; POST (202) starts a Codex sign-in or returns the one under way, DELETE cancels it |
| POST `/api/llm/codex/logout` | | as GET `/api/llm`; 409 while an analysis is running |
| GET `/api/jellyfin` | | `{configured, connected, checking, reason, url, user, users: [str], source: "env\|web"\|null, media: {ok: bool\|null, detail}, pairing}`; `pairing` is null or `{state: "waiting\|done\|failed", code, error}` |
| PUT `/api/jellyfin` | `{url?, api_key?, user?}` | as GET; tried before it is saved, 422 `{detail}` if it does not work |
| DELETE `/api/jellyfin` | | as GET; forgets the connection made in the web app |
| POST, DELETE `/api/jellyfin/pair` | `{url}` for POST | as GET; POST (202) asks Jellyfin for a Quick Connect code, DELETE cancels it |
| GET `/api/settings`, PUT same | partial `Settings` | `Settings` |
| GET `/api/episodes` | | `[{id, title, series, season, episode, status, error, progress, watched, translated, viewable}]`; status: `new, queued, analyzing, ready, error` |
| POST `/api/episodes/{id}/ingest` | `{force?: bool}` | 202 `{status}` |
| GET `/api/episodes/{id}/view` | | `{episode, analysis, forecast, cues: [BundleCue + {units: [Unit + {glossed: bool, shown_gloss, infinitive, p_known}]}]}` |
| GET `/api/playback` | | `{connected, episode_id, title, session_id, device, can_control, paused, position_ms, server_time_ms, reason}`; `position_ms` is valid at `server_time_ms` |
| POST `/api/playback/command` | `{command: "play"\|"pause"\|"seek", position_ms?}` | 204, or 409 `{detail}` |
| GET `/api/word` | `?episode_id&unit_id` | `{surface, lemma, pos, dictionary_form, verb_form (readable), gloss, senses: [{gloss, tags}], p_known, status}`; status: `learning, known, review` |
| POST `/api/taps` | `{episode_id, unit_id, action}` | 204 |
| GET `/api/quiz/{episode_id}` | `?kind=post\|warmup` | `{quiz_id, kind, items}` |
| GET `/api/placement` | | `{quiz_id, kind: "placement", items}` |
| POST `/api/quiz/{quiz_id}/answers` | `{answers: [{item_id, choice: int \| null}]}` | `{score, total, moved: [{word, direction: "up"\|"down", text}], theta_before, theta_after, results: [{item_id, correct, answer: int}]}` (also used for placement) |
| GET `/api/export` | | learner state as JSON |

Quiz item: `{item_id, format: "choice"|"self_rating"|"infinitive", word, sentence, highlight: [start, end] | null, choices: [str]}`.
For `self_rating`, choices are `["Knew it", "Vaguely", "New"]`. The correct index is never sent before grading.
`GET /` serves the web client from `spanglisher/web/dist`.

## Environment variables

`SPANGLISHER_DATA` (default `./data`), `SPANGLISHER_MEDIA` (folder: listed when Jellyfin is not connected, and where its
files are looked for), `JELLYFIN_URL`, `JELLYFIN_API_KEY`, `JELLYFIN_USER` (name), all three optional,
`SPANGLISHER_PATH_MAP` (`/jellyfin/path=/container/path`, comma-separated, optional),
`SPANGLISHER_PROVIDER` (`auto|codex|claude|dictionary`, until a choice is made in the web app), `SPANGLISHER_CODEX_BIN`,
`SPANGLISHER_CODEX_MODEL` (default `gpt-6.2-sol`; `default` passes no model), `SPANGLISHER_CODEX_EFFORT` (default `low`),
`SPANGLISHER_CODEX_PARALLEL` (1 to 8, default 4), `CODEX_HOME`, `SPANGLISHER_CLAUDE_BIN`, `SPANGLISHER_CLAUDE_MODEL` (default
`sonnet`), `SPANGLISHER_CLAUDE_EFFORT` (default `low`), `SPANGLISHER_CLAUDE_PARALLEL` (1 to 8, default 2), `CLAUDE_CONFIG_DIR`,
`SPANGLISHER_HOSTS` (extra host names the web app answers to).
Compose only: `MEDIA_DIR` (required), `JELLYFIN_MEDIA_PATH`, `PUID`, `PGID`, `SPANGLISHER_PORT`, `SPANGLISHER_MEM_LIMIT`,
`SPANGLISHER_SOURCE` (what to build), `WITH_CLAUDE` (build argument: 1 adds Claude Code to the image).
Data files (in the image `/data`, a named volume): `lexicon.sqlite`, `learner.sqlite`, `llm.json`,
`jellyfin.json`, `bundles/<episode id>.json`, `work/`, `codex/`, `claude/`.
