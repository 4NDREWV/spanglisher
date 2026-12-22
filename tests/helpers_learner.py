"""Stub lexicon, bundle builder and clock for the learner, gloss decision and quiz tests."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from datetime import datetime, timedelta

from spanglisher.learner import Learner
from spanglisher.lexicon import FormEntry, Sense
from spanglisher.models import AnalysisInfo, Bundle, BundleCue, EpisodeInfo, Morph, Token, Unit

_ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "t", "v"]
_VOWELS = "aiou"


def _pseudo_words(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    words: dict[str, None] = {}
    while len(words) < count:
        words["".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(3))] = None
    return list(words)


class StubLexicon:
    """600 made-up lemmas spread over Zipf 2.5 to 6.5, each with one made-up English gloss."""

    def __init__(self):
        lemmas, glosses = _pseudo_words(600, 1), _pseudo_words(600, 2)
        self.entries = {}
        for i, (lemma, gloss) in enumerate(zip(lemmas, glosses)):
            pos = ("NOUN", "VERB", "ADJ", "ADV")[i % 4]
            gloss = f"to {gloss}k" if pos == "VERB" else f"{gloss}k"
            self.entries[lemma, pos] = (2.5 + 4.0 * ((i * 37) % 600) / 600, gloss)
        self.form_map: dict[str, list[str]] = {}
        self.vulgar: set[str] = set()

    def zipf_at_rank(self, rank: int) -> float:
        return 7.4 - 0.9 * math.log10(max(1, rank))

    def lemma_zipf(self, lemma: str, pos: str | None = None) -> float:
        found = [z for (name, kind), (z, _) in self.entries.items() if name == lemma and pos in (None, kind)]
        return max(found, default=0.0)

    def zipf(self, surface: str) -> float:
        return self.lemma_zipf(surface)

    def senses(self, lemma: str, pos: str | None = None) -> list[Sense]:
        found = [
            Sense(gloss, ()) for (name, kind), (_, gloss) in self.entries.items()
            if name == lemma and pos in (None, kind)
        ]
        return [*found, Sense("something rude", ("vulgar",))] if lemma in self.vulgar else found

    def sample_lemmas(self, zipf_lo, zipf_hi, pos, limit, seed) -> list[tuple[str, str, float]]:
        rows = sorted(
            (lemma, kind, zipf) for (lemma, kind), (zipf, _) in self.entries.items()
            if zipf_lo <= zipf <= zipf_hi and pos in (None, kind)
        )
        return random.Random(seed).sample(rows, min(limit, len(rows)))

    def forms(self, form: str) -> list[FormEntry]:
        return [
            FormEntry(form, lemma, "VERB", Morph(), False, False) for lemma in self.form_map.get(form, [])
        ]

    def phrases(self) -> dict[str, str]:
        return {}

    def is_false_friend(self, lemma: str) -> bool:
        return False


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 1, 20, 0)

    def __call__(self) -> datetime:
        return self.now

    def next_day(self, days: int = 1) -> None:
        self.now += timedelta(days=days)


def make_learner(tmp_path, clock: Clock | None = None, name: str = "learner.sqlite") -> Learner:
    return Learner(tmp_path / name, StubLexicon(), clock=clock or Clock())


def zipf_for(learner: Learner, p_known: float) -> float:
    """The Zipf value of a word the learner knows with this probability."""
    return learner.theta + 0.3 * math.log(p_known / (1 - p_known))


def build_bundle(
    cues: list[str], words: dict[str, dict], episode_id: str = "ep1", seconds: float = 6.0
) -> Bundle:
    """Units come from `words`, keyed by surface text (spaces make a phrase); other words are skipped.

    Spec fields: lemma, pos, gloss, z, dictionary_form, plus any Unit field.
    """
    bundle_cues, units = [], []
    ordered = sorted(words, key=lambda surface: -len(surface.split()))
    for cue_id, text in enumerate(cues, 1):
        tokens = [
            Token(i=i, text=m.group(), start=m.start(), end=m.end(), lemma=m.group().lower(), pos="X",
                  is_word=m.group()[0].isalnum())
            for i, m in enumerate(re.finditer(r"\w+|[^\w\s]", text))
        ]
        bundle_cues.append(
            BundleCue(id=cue_id, start_ms=cue_id * 10_000, end_ms=cue_id * 10_000 + int(seconds * 1000),
                      es=text, tokens=tokens)
        )
        i = 0
        while i < len(tokens):
            if not tokens[i].is_word:
                i += 1
                continue
            for surface in ordered:
                parts = surface.lower().split()
                if [t.text.lower() for t in tokens[i : i + len(parts)]] == parts:
                    spec = dict(words[surface])
                    break
            else:
                parts, spec = [tokens[i].text.lower()], {"skip_reason": "function", "gloss": ""}
            end = i + len(parts)
            text_surface = text[tokens[i].start : tokens[end - 1].end]
            phrase = len(parts) > 1
            lemma = spec.pop("lemma", " ".join(parts))
            pos = spec.pop("pos", "NOUN")
            z = spec.pop("z", 3.0)
            units.append(
                Unit(
                    id=f"{cue_id}:{i}-{end}", cue_id=cue_id, token_start=i, token_end=end,
                    surface=text_surface, key=f"phrase:{lemma}" if phrase else f"{lemma}|{pos}",
                    kind="phrase" if phrase else "word", lemma=lemma, pos=pos,
                    dictionary_form=spec.pop("dictionary_form", lemma), zipf=z, z_eff=z, **spec,
                )
            )
            i = end
    counts = Counter(unit.key for unit in units)
    for unit in units:
        unit.recurrence = counts[unit.key]
    return Bundle(
        episode=EpisodeInfo(id=episode_id, title=episode_id),
        analysis=AnalysisInfo(provider="test", created_at="2026-12-01T00:00:00"),
        cues=bundle_cues, units=units,
    )
