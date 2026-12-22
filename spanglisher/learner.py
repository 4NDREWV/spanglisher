"""The viewer model: which words the viewer probably knows, from taps, quiz answers and viewing.

P(known) = sigmoid((z_eff - theta) / SCALE + offset). `theta` is the Zipf value of a coin-flip word and
`offset` is the word's own evidence in log-odds. Events are appended, never edited; the per-word and
per-form state is updated as each one arrives.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from spanglisher.lexicon import LexiconMissing
from spanglisher.models import Settings, Unit

SCHEMA_VERSION = 1
SCALE = 0.3
LEVEL_RANKS = {"A1": 500, "A1.5": 800, "A2": 1200, "B1": 2500, "B2": 4000}
HELP_CUTOFFS = {"less": 0.5, "default": 0.7, "more": 0.85}
GRADUATION_DAYS = 2

# An uncommon sense of a word is learned on its own, whatever the word's frequency.
UNCOMMON_SUFFIX = "~uncommon"
UNCOMMON_LOGIT = -2.0

# Word evidence: (log-odds step, limit on the resulting log-odds; None = no limit).
TAP_KNEW = (3.0, 2.0)  # at least this
TAP_DIDNT_KNOW = (-3.0, -2.0)  # at most this
ANSWER_CORRECT = {"post": (0.7, None), "warmup": (1.4, None), "placement": (1.4, None)}
ANSWER_WRONG = {"post": (-1.2, -0.2), "warmup": (-2.4, -1.5), "placement": (-2.4, -1.5)}
SELF_RATING = {"knew": (0.6, None), "vaguely": (-0.5, None), "new": (-1.5, -0.2)}
EXPOSURE_STEP, EXPOSURE_CAP = 0.15, 0.6

# Theta: one bounded online logistic step per quiz or placement answer.
GUESS = 0.25  # four choices
SLIP = 0.05
QUIZ_RATE, QUIZ_DECAY, QUIZ_RATE_MIN, QUIZ_MAX_STEP = 0.12, 30.0, 0.02, 0.1
PLACE_RATE, PLACE_DECAY, PLACE_MAX_STEP = 0.35, 8.0, 0.25
THETA_MIN, THETA_MAX = 1.5, 7.0
# Share of a full step. Post-quiz answers on words glossed minutes earlier give none: that is short-term
# memory, and counting it would drift theta one way or the other.
POST_WEIGHT, WARMUP_WEIGHT, SELF_RATING_WEIGHT = 0.6, 1.0, 0.5
SELF_RATING_TARGET = {"knew": 1.0, "vaguely": 0.35, "new": 0.0}

# Verb forms: log-odds = FORM_BASE - FORM_SLOPE * difficulty + FORM_LEVEL_GAIN * (A2 theta - theta) + offset.
FORM_BASE, FORM_SLOPE, FORM_LEVEL_GAIN = 3.0, 4.5, 2.0
FORM_SPLIT_P = 0.7  # a miss on a verb this well known is blamed on the form
FORM_TAP_STEP, FORM_TAP_RECOVERY = 2.5, 1.5
FORM_CORRECT = {"post": 0.5, "warmup": 1.0, "placement": 1.0}
FORM_WRONG = {"post": -0.75, "warmup": -1.5, "placement": -1.5}

TapAction = Literal["knew", "didnt_know", "review", "stop", "reset"]
AnswerKind = Literal["post", "warmup", "placement"]

_TABLES = """
CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE words (
    key TEXT PRIMARY KEY, offset REAL NOT NULL, correct_days TEXT NOT NULL, stopped INTEGER NOT NULL,
    review INTEGER NOT NULL, missed_day TEXT, exposure REAL NOT NULL, answered_day TEXT);
CREATE TABLE forms (form_key TEXT PRIMARY KEY, offset REAL NOT NULL);
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, day TEXT NOT NULL, type TEXT NOT NULL,
    key TEXT, episode_id TEXT, unit_id TEXT, data TEXT NOT NULL);
CREATE INDEX events_tap ON events (episode_id, type);
CREATE INDEX events_key ON events (key, type);
CREATE TABLE exposures (episode_id TEXT NOT NULL, key TEXT NOT NULL, PRIMARY KEY (episode_id, key));
CREATE TABLE contexts (
    key TEXT NOT NULL, episode_id TEXT NOT NULL, day TEXT NOT NULL, data TEXT NOT NULL,
    PRIMARY KEY (key, episode_id));
CREATE TABLE quizzes (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, episode_id TEXT, day TEXT NOT NULL, result TEXT);
CREATE TABLE quiz_items (
    quiz_id TEXT NOT NULL REFERENCES quizzes (id) ON DELETE CASCADE, pos INTEGER NOT NULL,
    data TEXT NOT NULL, PRIMARY KEY (quiz_id, pos));
"""

# Export and import order: parents before children.
_COLUMNS = {
    "words": "key offset correct_days stopped review missed_day exposure answered_day",
    "forms": "form_key offset",
    "events": "id ts day type key episode_id unit_id data",
    "exposures": "episode_id key",
    "contexts": "key episode_id day data",
    "quizzes": "id kind episode_id day result",
    "quiz_items": "quiz_id pos data",
}

_NEW_WORD = {
    "offset": 0.0, "correct_days": "[]", "stopped": 0, "review": 0, "missed_day": None, "exposure": 0.0,
    "answered_day": None,
}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-_clamp(x, -30.0, 30.0)))


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def _base_key(key: str) -> str:
    return key.removesuffix(UNCOMMON_SUFFIX)


class Learner:
    def __init__(self, path: Path, lexicon, *, clock: Callable[[], datetime] | None = None):
        self.lexicon = lexicon
        self._clock = clock or datetime.now
        self._lock = threading.RLock()
        self._depth = 0
        self._cache: tuple[dict, dict, float] | None = None  # words, forms, theta: see snapshot()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        with self.transaction():
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"learner database is version {version}, newer than {SCHEMA_VERSION}")
            if version == 0:
                for statement in _TABLES.split(";"):
                    if statement.strip():
                        self._db.execute(statement)
                self._db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                settings = Settings()
                self._set_meta("settings", settings.model_dump())
                self._reset_theta(settings.level)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Hold the lock and apply everything inside at once. Nested uses join the outer transaction."""
        with self._lock:
            self._cache = None  # whatever is written now, later reads must see it
            if self._depth == 0:
                self._db.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield
            except BaseException:
                if self._depth == 1:
                    self._db.execute("ROLLBACK")
                raise
            else:
                if self._depth == 1:
                    self._db.execute("COMMIT")
            finally:
                self._depth -= 1

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        """Read all word and form state once, for loops over thousands of words. Holds the lock.

        Any write inside goes through `transaction()`, which drops the snapshot, so reads stay correct.
        """
        with self._lock:
            words = {row["key"]: dict(row) for row in self._all("SELECT * FROM words")}
            forms = {row["form_key"]: row["offset"] for row in self._all("SELECT * FROM forms")}
            self._cache = (words, forms, self.theta)
            try:
                yield
            finally:
                self._cache = None

    def today(self) -> date:
        return self._clock().date()

    def _all(self, sql: str, *args) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _one(self, sql: str, *args) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def _meta(self, name: str, default=None):
        row = self._one("SELECT v FROM meta WHERE k = ?", name)
        return default if row is None else json.loads(row["v"])

    def _set_meta(self, name: str, value) -> None:
        self._db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (name, json.dumps(value)))

    def _event(self, type_: str, key=None, episode_id=None, unit_id=None, day=None, **data) -> None:
        self._db.execute(
            "INSERT INTO events (ts, day, type, key, episode_id, unit_id, data) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (self._clock().isoformat(), (day or self.today()).isoformat(), type_, key, episode_id, unit_id,
             json.dumps(data)),
        )

    # --- settings and theta ---------------------------------------------------------------------

    @property
    def settings(self) -> Settings:
        return Settings(**self._meta("settings"))

    def update_settings(self, **changes) -> Settings:
        unknown = set(changes) - set(Settings.model_fields)
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        with self.transaction():
            old = self.settings
            new = Settings(**{**old.model_dump(), **changes})
            self._set_meta("settings", new.model_dump())
            if new.level != old.level:
                self._reset_theta(new.level)
            self._event("settings", **changes)
        return new

    def _reset_theta(self, level: str) -> None:
        try:
            theta = self.lexicon.zipf_at_rank(LEVEL_RANKS[level])
        except LexiconMissing:  # still being built: worked out when first needed
            theta = None
        self._set_meta("theta", theta)
        self._set_meta("quiz_steps", 0)
        self._set_meta("placement_steps", 0)

    @property
    def theta(self) -> float:
        with self._lock:
            if self._cache:
                return self._cache[2]
            theta = self._meta("theta")
            if theta is None:
                theta = self.lexicon.zipf_at_rank(LEVEL_RANKS[self.settings.level])
                self._set_meta("theta", theta)
            return theta

    def begin_placement(self) -> None:
        """Let a new placement test take large steps again."""
        with self.transaction():
            self._set_meta("placement_steps", 0)

    def _step_theta(self, z: float, *, target: float, guess: float, kind: str, weight: float) -> None:
        theta = self.theta
        known = sigmoid((z - theta) / SCALE)
        span = 1.0 - guess - SLIP
        p_correct = _clamp(guess + span * known, 1e-6, 1 - 1e-6)
        slope = -span * known * (1 - known) / SCALE  # d p_correct / d theta
        gradient = slope * (target / p_correct - (1 - target) / (1 - p_correct))
        counter = "placement_steps" if kind == "placement" else "quiz_steps"
        n = self._meta(counter, 0)
        if kind == "placement":
            rate, limit = PLACE_RATE / (1 + n / PLACE_DECAY), PLACE_MAX_STEP
        else:
            rate, limit = max(QUIZ_RATE_MIN, QUIZ_RATE / (1 + n / QUIZ_DECAY)), QUIZ_MAX_STEP
        step = _clamp(rate * gradient * weight, -limit, limit)
        self._set_meta("theta", _clamp(theta + step, THETA_MIN, THETA_MAX))
        self._set_meta(counter, n + 1)

    # --- word and form state --------------------------------------------------------------------

    @staticmethod
    def key_of(unit: Unit) -> str:
        """Learner identity of a unit: its key, kept apart for an uncommon sense."""
        return unit.key + UNCOMMON_SUFFIX if unit.uncommon_sense else unit.key

    def _word(self, key: str) -> dict:
        with self._lock:
            if self._cache:
                row = self._cache[0].get(key)
            else:
                row = self._one("SELECT * FROM words WHERE key = ?", key)
        return dict(row) if row else {"key": key, **_NEW_WORD}

    def _save_word(self, word: dict) -> None:
        names = _COLUMNS["words"].split()
        marks = ", ".join("?" * len(names))
        self._db.execute(
            f"INSERT OR REPLACE INTO words ({', '.join(names)}) VALUES ({marks})", [word[n] for n in names]
        )

    def _prior(self, key: str, z_eff: float) -> float:
        if key.endswith(UNCOMMON_SUFFIX):
            return UNCOMMON_LOGIT
        return (z_eff - self.theta) / SCALE

    def _apply(self, word: dict, z_eff: float, evidence: tuple[float, float | None]) -> None:
        """Move a word's log-odds by a step, then enforce the floor (positive) or ceiling (negative)."""
        step, limit = evidence
        prior = self._prior(word["key"], z_eff)
        logit = prior + word["offset"] + step
        if limit is not None:
            logit = max(logit, limit) if step > 0 else min(logit, limit)
        word["offset"] = _clamp(logit - prior, -30.0, 30.0)

    def _form_offset(self, form_key: str) -> float:
        with self._lock:
            if self._cache:
                return self._cache[1].get(form_key, 0.0)
            row = self._one("SELECT offset FROM forms WHERE form_key = ?", form_key)
        return row["offset"] if row else 0.0

    def _set_form_offset(self, form_key: str, value: float) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO forms VALUES (?, ?)", (form_key, _clamp(value, -6.0, 6.0))
        )

    def p_known_key(self, key: str, z_eff: float) -> float:
        with self._lock:
            if self.is_stopped(key):
                return 1.0
            return sigmoid(self._prior(key, z_eff) + self._word(key)["offset"])

    def p_known(self, unit: Unit) -> float:
        return self.p_known_key(self.key_of(unit), unit.z_eff)

    def p_form_known(self, unit: Unit) -> float:
        if not unit.form_key:
            return 1.0
        with self._lock:
            level = self.lexicon.zipf_at_rank(LEVEL_RANKS["A2"]) - self.theta
            return sigmoid(
                FORM_BASE - FORM_SLOPE * unit.form_difficulty + FORM_LEVEL_GAIN * level
                + self._form_offset(unit.form_key)
            )

    def form_missed(self, form_key: str) -> bool:
        return self._form_offset(form_key) < 0

    def is_stopped(self, key: str) -> bool:
        return bool(self._word(_base_key(key))["stopped"])

    def correct_days(self, key: str) -> int:
        """Separate days with a correct quiz answer since the last miss."""
        return len(json.loads(self._word(key)["correct_days"]))

    def is_graduated(self, key: str) -> bool:
        """Known for good: stopped by the viewer, or answered correctly on two separate days."""
        with self._lock:
            return self.is_stopped(key) or self.correct_days(key) >= GRADUATION_DAYS

    def is_doubted(self, key: str) -> bool:
        """Whether the word's own evidence puts it below what its frequency alone says."""
        return self._word(key)["offset"] < 0

    def is_review(self, key: str) -> bool:
        return bool(self._word(key)["review"])

    def is_missed(self, key: str) -> bool:
        return self._word(key)["missed_day"] is not None

    def answered_day(self, key: str) -> date | None:
        day = self._word(key)["answered_day"]
        return date.fromisoformat(day) if day else None

    def status(self, key: str) -> Literal["learning", "known", "review"]:
        if self.is_review(key):
            return "review"
        return "known" if self.is_graduated(key) else "learning"

    # --- evidence -------------------------------------------------------------------------------

    def record_tap(self, episode_id: str, unit: Unit, action: TapAction) -> None:
        if action not in ("knew", "didnt_know", "review", "stop", "reset"):
            raise ValueError(f"unknown tap action: {action}")
        key = self.key_of(unit)
        with self.transaction():
            last = self._one(
                "SELECT data FROM events WHERE episode_id = ? AND type = 'tap' AND unit_id = ? AND key = ? "
                "ORDER BY id DESC LIMIT 1", episode_id, unit.id, key,
            )
            if last and json.loads(last["data"])["action"] == action:
                return  # a double tap is one piece of evidence
            target = "word"
            if action == "reset":
                self._db.execute(
                    "DELETE FROM words WHERE key IN (?, ?)", (unit.key, unit.key + UNCOMMON_SUFFIX)
                )
            elif action == "stop":
                for name in {unit.key, key}:
                    word = self._word(name)
                    word.update(stopped=int(name == unit.key), review=0, missed_day=None)
                    self._save_word(word)
            elif action == "didnt_know" and self._is_form_miss(unit):
                target = "form"
                self._set_form_offset(unit.form_key, self._form_offset(unit.form_key) - FORM_TAP_STEP)
                word = self._word(key)
                word["missed_day"] = self.today().isoformat()
                self._save_word(word)
            else:
                if action != "knew":  # a newer statement overrides "stop glossing this"
                    base = self._word(unit.key)
                    base["stopped"] = 0
                    self._save_word(base)
                word = self._word(key)
                if action == "knew":
                    self._apply(word, unit.z_eff, TAP_KNEW)
                    word.update(review=0, missed_day=None)
                    if unit.form_key and self.form_missed(unit.form_key):
                        recovered = self._form_offset(unit.form_key) + FORM_TAP_RECOVERY
                        self._set_form_offset(unit.form_key, min(0.0, recovered))
                elif action == "didnt_know":
                    self._apply(word, unit.z_eff, TAP_DIDNT_KNOW)
                    word.update(correct_days="[]", missed_day=self.today().isoformat())
                else:  # review
                    word["review"] = 1
                self._save_word(word)
            if action in ("didnt_know", "review", "knew"):
                self.save_context(key, episode_id, unit)
            self._event("tap", key, episode_id, unit.id, action=action, target=target)

    def _is_form_miss(self, unit: Unit) -> bool:
        if not unit.form_key or unit.surface.casefold() == unit.dictionary_form.casefold():
            return False
        return self.p_known(unit) >= FORM_SPLIT_P

    def tapped_unknown(self, episode_id: str) -> set[str]:
        """Keys whose latest tap on some occurrence in this episode is "didn't know"."""
        latest = {}
        for row in self._all(
            "SELECT key, unit_id, data FROM events WHERE episode_id = ? AND type = 'tap' ORDER BY id",
            episode_id,
        ):
            latest[row["unit_id"], row["key"]] = json.loads(row["data"])["action"]
        return {key for (_, key), action in latest.items() if action == "didnt_know"}

    def record_answer(
        self,
        unit_key: str,
        *,
        correct: bool,
        kind: AnswerKind,
        z_eff: float,
        form_key: str | None,
        episode_id: str | None,
        day: date | None = None,
        item_format: Literal["choice", "self_rating", "infinitive"] = "choice",
        glossed: bool = False,
        rating: Literal["knew", "vaguely", "new"] | None = None,
    ) -> None:
        """Apply one quiz or placement answer.

        `unit_key` is `key_of(unit)`. `glossed` means the word was glossed in the episode just watched.
        An infinitive question tests the verb form only. A self rating uses `rating`, not `correct`.
        """
        if kind not in ANSWER_CORRECT:
            raise ValueError(f"unknown answer kind: {kind}")
        day = day or self.today()
        if item_format == "self_rating":
            rating = rating or ("knew" if correct else "new")
        with self.transaction():
            if item_format == "infinitive":
                if form_key:
                    delta = FORM_CORRECT[kind] if correct else FORM_WRONG[kind]
                    self._set_form_offset(form_key, self._form_offset(form_key) + delta)
                word = self._word(unit_key)
                if not correct:
                    word["missed_day"] = day.isoformat()
            else:
                word = self._answer_word(unit_key, correct, kind, z_eff, day, item_format, glossed, rating)
            # A miss is made good by a delayed correct answer, not by one on the same day.
            if correct and word["missed_day"] and (kind == "warmup" or day.isoformat() > word["missed_day"]):
                word["missed_day"] = None
            word["answered_day"] = day.isoformat()
            self._save_word(word)
            self._event(
                "answer", unit_key, episode_id, day=day, kind=kind, format=item_format, correct=correct,
                rating=rating, z_eff=z_eff, form_key=form_key, glossed=glossed,
            )

    def _answer_word(self, key, correct, kind, z_eff, day, item_format, glossed, rating) -> dict:
        self_rated = item_format == "self_rating"
        # Theta first, so the floor or ceiling below still holds afterwards. Only a first meeting says
        # something about the frequency curve: a word tapped or asked before was picked or taught because
        # of what the viewer knows, and counting it pulls theta off. Placement always counts.
        primed = kind == "post" and glossed
        met = kind != "placement" and self._one(
            "SELECT 1 FROM events WHERE key = ? AND type IN ('tap', 'answer') LIMIT 1", key
        )
        if not (primed or met or key.endswith(UNCOMMON_SUFFIX) or self.is_stopped(key)):
            weight = {"post": POST_WEIGHT, "warmup": WARMUP_WEIGHT, "placement": 1.0}[kind]
            target = SELF_RATING_TARGET[rating] if self_rated else float(correct)
            self._step_theta(
                z_eff, target=target, guess=0.0 if self_rated else GUESS, kind=kind,
                weight=weight * (SELF_RATING_WEIGHT if self_rated else 1.0),
            )
        word = self._word(key)
        if self_rated:
            self._apply(word, z_eff, SELF_RATING[rating])
            failed, passed = rating == "new", False  # a self rating never counts towards graduation
        else:
            self._apply(word, z_eff, (ANSWER_CORRECT if correct else ANSWER_WRONG)[kind])
            failed, passed = not correct, correct and kind in ("post", "warmup")
        if failed:
            word.update(correct_days="[]", missed_day=day.isoformat())
        elif passed:
            days = json.loads(word["correct_days"])
            if day.isoformat() not in days:
                word["correct_days"] = json.dumps([*days, day.isoformat()][-GRADUATION_DAYS:])
        return word

    def record_exposures(self, episode_id: str, units: Iterable[Unit]) -> None:
        """Small credit for words met in a watched episode without a "didn't know". Once per episode."""
        with self.transaction():
            cutoff = HELP_CUTOFFS[self.settings.help]
            tapped = self.tapped_unknown(episode_id)
            for unit in units:
                if unit.skip_reason:
                    continue
                key = self.key_of(unit)
                if unit.gloss and self.p_known(unit) < cutoff:
                    self.save_context(key, episode_id, unit)  # warm-up material without a post quiz
                if key in tapped or self.is_stopped(key):
                    continue
                cursor = self._db.execute(
                    "INSERT OR IGNORE INTO exposures VALUES (?, ?)", (episode_id, key)
                )
                word = self._word(key)
                credit = min(EXPOSURE_STEP, EXPOSURE_CAP - word["exposure"])
                if cursor.rowcount and credit > 1e-9:
                    word["offset"] += credit
                    word["exposure"] += credit
                    self._save_word(word)
                    self._event("exposure", key, episode_id, unit.id)

    # --- words met, for carry-over and warm-up questions ----------------------------------------

    def save_context(
        self, key: str, episode_id: str, unit: Unit, sentence: str = "", highlight: list[int] | None = None
    ) -> None:
        """Remember a word as met in an episode. An empty sentence never replaces a stored one."""
        with self.transaction():
            data = json.dumps(
                {"unit": unit.model_dump(mode="json"), "sentence": sentence, "highlight": highlight}
            )
            verb = "REPLACE" if sentence else "IGNORE"
            self._db.execute(
                f"INSERT OR {verb} INTO contexts VALUES (?, ?, ?, ?)",
                (key, episode_id, self.today().isoformat(), data),
            )

    def contexts(self, exclude_episode: str | None = None) -> dict[str, dict]:
        """Best stored context per key from other episodes: with a sentence if any, newest first."""
        best: dict[str, dict] = {}
        for row in self._all("SELECT key, episode_id, day, data FROM contexts ORDER BY day, rowid"):
            if row["episode_id"] == exclude_episode:
                continue
            found = {"episode_id": row["episode_id"], "day": row["day"], **json.loads(row["data"])}
            if found["sentence"] or not best.get(row["key"], {}).get("sentence"):
                best[row["key"]] = found
        return best

    # --- quizzes --------------------------------------------------------------------------------

    def save_quiz(self, quiz_id: str, kind: str, episode_id: str | None, items: list[dict]) -> None:
        with self.transaction():
            self._db.execute(
                "INSERT INTO quizzes VALUES (?, ?, ?, ?, NULL)",
                (quiz_id, kind, episode_id, self.today().isoformat()),
            )
            self._db.executemany(
                "INSERT INTO quiz_items VALUES (?, ?, ?)",
                [(quiz_id, pos, json.dumps(item)) for pos, item in enumerate(items)],
            )

    def load_quiz(self, quiz_id: str) -> dict | None:
        """The stored quiz, including the correct answers. `result` is None until it is graded."""
        with self._lock:
            row = self._one("SELECT * FROM quizzes WHERE id = ?", quiz_id)
            if row is None:
                return None
            items = self._all("SELECT data FROM quiz_items WHERE quiz_id = ? ORDER BY pos", quiz_id)
            return {
                **dict(row),
                "result": json.loads(row["result"]) if row["result"] else None,
                "items": [json.loads(item["data"]) for item in items],
            }

    def finish_quiz(self, quiz_id: str, result: dict) -> None:
        with self.transaction():
            self._db.execute("UPDATE quizzes SET result = ? WHERE id = ?", (json.dumps(result), quiz_id))

    def quiz_keys(self, episode_id: str, kind: str, day: date) -> set[str]:
        rows = self._all(
            "SELECT i.data FROM quiz_items i JOIN quizzes q ON q.id = i.quiz_id "
            "WHERE q.episode_id = ? AND q.kind = ? AND q.day = ?", episode_id, kind, day.isoformat(),
        )
        return {json.loads(row["data"])["key"] for row in rows}

    # --- backup ---------------------------------------------------------------------------------

    def export(self) -> dict:
        with self.transaction():
            _ = self.theta  # an export carries the number
            state = {
                "schema_version": SCHEMA_VERSION,
                "meta": {row["k"]: json.loads(row["v"]) for row in self._all("SELECT * FROM meta")},
            }
            for table in _COLUMNS:
                state[table] = [dict(row) for row in self._all(f"SELECT * FROM {table}")]
            state["settings"] = state["meta"]["settings"]
            state["theta"] = state["meta"]["theta"]
            return state

    def import_state(self, state: dict) -> None:
        """Replace everything with an `export()`. Nothing changes if the data is bad."""
        if state.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"cannot import schema version {state.get('schema_version')!r}")
        with self.transaction():
            settings = Settings(**state["meta"]["settings"])
            for table in reversed(_COLUMNS):
                self._db.execute(f"DELETE FROM {table}")
            self._db.execute("DELETE FROM meta")
            for name, value in state["meta"].items():
                self._set_meta(name, value)
            self._set_meta("settings", settings.model_dump())
            self._set_meta("theta", float(state["meta"]["theta"]))
            for table, columns in _COLUMNS.items():
                names = columns.split()
                self._db.executemany(
                    f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                    [[row[n] for n in names] for row in state[table]],
                )
