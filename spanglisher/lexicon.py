"""Read-only access to the lexicon built by lexicon_build."""

from __future__ import annotations

import json
import math
import random
import sqlite3
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .models import Morph

RESOURCES = Path(__file__).parent / "resources"


class LexiconMissing(FileNotFoundError):
    pass


@dataclass(frozen=True)
class FormEntry:
    form: str
    lemma: str
    pos: str
    morph: Morph
    irregular: bool
    rare: bool


@dataclass(frozen=True)
class Sense:
    gloss: str
    tags: tuple[str, ...]


class Lexicon:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise LexiconMissing(f"No lexicon at {self.path}. Run `spanglisher build-lexicon` first.")
        self._local = threading.local()
        lines = (RESOURCES / "false_friends.txt").read_text(encoding="utf-8").splitlines()
        self._false_friends = frozenset(
            line.strip().lower() for line in lines if line.strip() and not line.startswith("#")
        )
        self._forms = lru_cache(maxsize=20_000)(self._load_forms)
        self._senses = lru_cache(maxsize=10_000)(self._load_senses)
        self._zipf = lru_cache(maxsize=20_000)(self._load_zipf)
        self._lemma_zipf = lru_cache(maxsize=20_000)(self._load_lemma_zipf)

    def _query(self, sql: str, *args) -> list[tuple]:
        db = getattr(self._local, "db", None)
        if db is None:
            db = self._local.db = sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)
        return db.execute(sql, args).fetchall()

    def forms(self, form: str) -> list[FormEntry]:
        return list(self._forms(form.lower()))

    def _load_forms(self, form: str) -> tuple[FormEntry, ...]:
        rows = self._query(
            "SELECT l.lemma, l.pos, m.verb_form, m.mood, m.tense, m.person, m.number, f.flags "
            "FROM forms f JOIN lemmas l ON l.id = f.lemma_id JOIN morphs m ON m.id = f.morph_id "
            "WHERE f.form = ? ORDER BY l.count DESC, l.lemma, l.pos, f.flags, "
            # third person before first, indicative before the rest: the likelier reading of "daba"
            "m.mood != 'Ind', m.person != 3, m.id",
            form,
        )
        return tuple(
            FormEntry(form, lemma, pos,
                      Morph(verb_form=vf, mood=mood, tense=tense, person=person, number=number),
                      bool(flags & 1), bool(flags & 2))
            for lemma, pos, vf, mood, tense, person, number, flags in rows
        )

    def senses(self, lemma: str, pos: str | None = None) -> list[Sense]:
        return list(self._senses(lemma, pos))

    def _load_senses(self, lemma: str, pos: str | None) -> tuple[Sense, ...]:
        rows = self._query(
            "SELECT s.gloss, s.tags FROM lemmas l JOIN senses s ON s.lemma_id = l.id "
            "WHERE l.lemma = ? AND (? IS NULL OR l.pos = ?) ORDER BY l.count DESC, l.id, s.ord",
            lemma, pos, pos,
        )
        return tuple(Sense(gloss, tuple(json.loads(tags))) for gloss, tags in rows)

    def zipf(self, surface: str) -> float:
        return self._zipf(surface.lower())

    def _load_zipf(self, surface: str) -> float:
        rows = self._query("SELECT zipf FROM freq WHERE surface = ?", surface)
        return rows[0][0] if rows else 0.0

    def lemma_zipf(self, lemma: str, pos: str | None = None) -> float:
        return self._lemma_zipf(lemma, pos)

    def _load_lemma_zipf(self, lemma: str, pos: str | None) -> float:
        if pos is not None:
            rows = self._query("SELECT zipf FROM lemmas WHERE lemma = ? AND pos = ?", lemma, pos)
            return rows[0][0] if rows else 0.0
        rows = self._query(
            "SELECT SUM(count), (SELECT value FROM meta WHERE key = 'total_count') "
            "FROM lemmas WHERE lemma = ? AND pos != 'PROPN'", lemma,
        )
        count, total = rows[0]
        return max(0.0, math.log10(count / int(total) * 1e9)) if count else 0.0

    def zipf_at_rank(self, rank: int) -> float:
        rows = self._query(
            "SELECT zipf FROM lemmas WHERE rank <= ? ORDER BY rank DESC LIMIT 1", max(1, rank)
        )
        return rows[0][0] if rows else 0.0

    def sample_lemmas(self, zipf_lo: float, zipf_hi: float, pos: str | None, limit: int,
                      seed: int) -> list[tuple[str, str, float]]:
        rows = self._query(
            "SELECT lemma, pos, zipf FROM lemmas l WHERE zipf >= ? AND zipf <= ? AND rank IS NOT NULL "
            "AND (? IS NULL OR pos = ?) AND EXISTS (SELECT 1 FROM senses s WHERE s.lemma_id = l.id) "
            "ORDER BY lemma, pos",
            zipf_lo, zipf_hi, pos, pos,
        )
        return random.Random(seed).sample(rows, max(0, min(limit, len(rows))))

    def phrases(self) -> dict[str, str]:
        return dict(self._query("SELECT phrase, gloss FROM phrases"))

    def is_false_friend(self, lemma: str) -> bool:
        return lemma.lower() in self._false_friends
