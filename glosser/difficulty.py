"""User-independent difficulty of words and verb forms.

All numbers are starting guesses. Shifts to the frequency are small and bounded, so frequency stays the
main signal.
"""

from __future__ import annotations

from .models import Morph

FORM_HARD = 0.5  # form_difficulty from which even a very frequent verb is not skipped as "frequent"

# Added to the lemma's Zipf frequency. Positive means easier.
COGNATE_SHIFT = 0.8
FALSE_FRIEND_SHIFT = -0.8
POS_SHIFT = {"ADJ": -0.1, "ADV": -0.1, "INTJ": 0.3}
LONG_WORD = 9  # letters; each one beyond this costs LENGTH_STEP
LENGTH_STEP = 0.05
LENGTH_LIMIT = 0.25
SHIFT_LIMIT = 1.0

# Zipf values that map to difficulty 0 and 1.
EASY_ZIPF, HARD_ZIPF = 6.0, 2.5

TENSE_BASE = {
    ("Ind", "Pres"): 0.05, ("Ind", "Past"): 0.3, ("Ind", "Imp"): 0.25, ("Ind", "Fut"): 0.3,
    ("Cnd", None): 0.35, ("Sub", "Pres"): 0.45, ("Sub", "Imp"): 0.65, ("Sub", "Fut"): 0.9,
    ("Imp", None): 0.25,
}
NONFINITE_BASE = {"Inf": 0.0, "Ger": 0.1, "Part": 0.15}
IRREGULAR_COST = 0.2
CLITIC_COST = 0.1  # per attached pronoun
RARITY_COST = 0.35  # a form far rarer than its lemma
RARITY_FROM, RARITY_SPAN = 1.5, 2.5  # gap in Zipf units between lemma and surface form
COMMON_VERB = 5.5  # lemma Zipf; the present indicative of these is easy, however irregular
COMMON_FORM = 5.5  # surface Zipf; forms heard this often are easier than their grammar suggests
COMMON_COMMAND = 5.0  # commands ("dime", "vete") are learned as chunks
COMMON_DISCOUNT = 0.6

PHRASE_PENALTY_VERBAL = 1.2  # "echar de menos" is harder than "echar" and "menos"
PHRASE_PENALTY_OTHER = 0.8
PHRASE_ZIPF_RANGE = (2.0, 4.5)  # even idioms of very common words are opaque to a beginner


def z_effective(zipf: float, lemma: str, pos: str, *, cognate: bool = False,
                false_friend: bool = False) -> float:
    shift = POS_SHIFT.get(pos, 0.0)
    shift -= min(LENGTH_LIMIT, LENGTH_STEP * max(0, len(lemma) - LONG_WORD))
    if cognate:
        shift += COGNATE_SHIFT
    if false_friend:
        shift += FALSE_FRIEND_SHIFT
    return max(0.0, zipf + max(-SHIFT_LIMIT, min(SHIFT_LIMIT, shift)))


def word_difficulty(z_eff: float) -> float:
    return _clamp((EASY_ZIPF - z_eff) / (EASY_ZIPF - HARD_ZIPF))


def phrase_zipf(content_zipfs: list[float], *, verbal: bool) -> float:
    """A stand-in frequency for a multiword unit: its rarest content word, less an idiom penalty.

    There is no frequency list for phrases. Taking the commonest word would make opaque idioms look easy.
    """
    base = min((z for z in content_zipfs if z > 0), default=0.0)
    low, high = PHRASE_ZIPF_RANGE
    return max(low, min(high, base - (PHRASE_PENALTY_VERBAL if verbal else PHRASE_PENALTY_OTHER)))


def form_difficulty(morph: Morph, *, irregular: bool, surface_zipf: float, lemma_zipf: float,
                    clitics: int = 0) -> float:
    """How hard the verb form is to read, apart from the meaning of the verb."""
    if morph.verb_form in NONFINITE_BASE:
        base = NONFINITE_BASE[morph.verb_form]
    elif morph.verb_form == "Fin":
        tense = None if morph.mood in ("Cnd", "Imp") else morph.tense
        base = TENSE_BASE.get((morph.mood, tense), 0.3)
    else:
        return 0.0
    attached = CLITIC_COST * clitics
    if morph.mood == "Ind" and morph.tense == "Pres" and lemma_zipf >= COMMON_VERB:
        return _clamp(base + attached)  # "es", "tengo", "voy", "vais", "quiero"
    score = base + attached + (IRREGULAR_COST if irregular else 0.0)
    if surface_zipf > 0:
        gap = lemma_zipf - surface_zipf
        score += RARITY_COST * _clamp((gap - RARITY_FROM) / RARITY_SPAN)
    threshold = COMMON_COMMAND if morph.mood == "Imp" else COMMON_FORM
    if surface_zipf >= threshold:
        score *= COMMON_DISCOUNT
    return _clamp(score)


def form_key(morph: Morph, irregular: bool) -> str | None:
    """The kind of verb form, e.g. "Ind.Past.regular" or "Sub.Imp.irregular"."""
    if morph.verb_form == "Fin":
        parts = [morph.mood, None if morph.mood in ("Cnd", "Imp") else morph.tense]
    else:
        parts = [morph.verb_form]
    kept = [part for part in parts if part]
    return ".".join([*kept, "irregular" if irregular else "regular"]) if kept else None


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 3)
