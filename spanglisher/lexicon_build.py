"""Build lexicon.sqlite from the kaikki.org Wiktionary extract and an OpenSubtitles frequency list."""

from __future__ import annotations

import fcntl
import gzip
import json
import math
import os
import re
import shutil
import sqlite3
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

KAIKKI_URL = "https://kaikki.org/dictionary/Spanish/kaikki.org-dictionary-Spanish.jsonl.gz"
FREQ_URLS = [
    "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/es/es_full.txt",
    "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/es/es_50k.txt",
]
RESOURCES = Path(__file__).parent / "resources"

IRREGULAR, RARE, FROM_SENSE = 1, 2, 4
MIN_SURFACE_COUNT = 3  # rarer surfaces are kept only when the dictionary knows them

POS_MAP = {
    "noun": "NOUN", "verb": "VERB", "adj": "ADJ", "adv": "ADV", "intj": "INTJ", "name": "PROPN",
    "prep": "ADP", "prep_phrase": "PHRASE", "conj": "CCONJ", "pron": "PRON", "det": "DET",
    "article": "DET", "num": "NUM", "contraction": "ADP", "phrase": "PHRASE", "proverb": "PHRASE",
}
SUBORDINATORS = {
    "que", "porque", "si", "aunque", "como", "cuando", "mientras", "pues", "conforme", "según", "apenas",
}
ALPHA = re.compile(r"[^\W\d_]+")

REGIONS = {
    "Latin-America", "Mexico", "Argentina", "Chile", "Colombia", "Peru", "Venezuela", "Cuba", "Uruguay",
    "Paraguay", "Bolivia", "Ecuador", "Guatemala", "Honduras", "El-Salvador", "Nicaragua", "Costa-Rica",
    "Panama", "Dominican-Republic", "Puerto-Rico", "Central-America", "South-America", "Caribbean",
    "Rioplatense", "Andes", "Philippines", "US", "Louisiana", "New-Mexico", "North-America",
}
OLD = {
    "obsolete", "archaic", "dated", "rare", "historical", "neologism", "gender-neutral", "nonstandard",
    "proscribed", "misspelling", "pronunciation-spelling",
}
RARE_TAGS = {"archaic", "obsolete", "rare"}

CLITIC_SINGLE = ["me", "te", "se", "nos", "os", "lo", "la", "le", "los", "las", "les"]
CLITICS = CLITIC_SINGLE + [
    a + b for a in ["me", "te", "se", "nos", "os"] for b in ["me", "te", "nos", "lo", "la", "le", "los",
                                                           "las", "les"]
]
REFLEXIVE_PRONOUNS = {"me", "te", "se", "nos", "os"}
UNACCENT = str.maketrans("áéíóú", "aeiou")

FUNCTION_WORDS = frozenset(re.findall(r"\w+", """
a al ante bajo con contra de del desde en entre hacia hasta para por sin sobre tras el la los las un una unos
unas lo y e o u ni que si como pero mas me te se le les nos os mi tu su mis tus sus yo tú él ella ello
nosotros vosotros ellos ellas usted ustedes este esta esto ese esa eso aquel aquella no sí ya muy más menos
tan
"""))

# Share of a lemma's occurrences that a given slot is expected to take, used to split shared surfaces.
VERB_SLOTS = {
    ("Fin", "Ind", "Pres", 1, "Sing"): 0.07, ("Fin", "Ind", "Pres", 2, "Sing"): 0.07,
    ("Fin", "Ind", "Pres", 3, "Sing"): 0.14, ("Fin", "Ind", "Pres", 1, "Plur"): 0.03,
    ("Fin", "Ind", "Pres", 2, "Plur"): 0.005, ("Fin", "Ind", "Pres", 3, "Plur"): 0.05,
    ("Fin", "Ind", "Past", 1, "Sing"): 0.03, ("Fin", "Ind", "Past", 2, "Sing"): 0.02,
    ("Fin", "Ind", "Past", 3, "Sing"): 0.05, ("Fin", "Ind", "Imp", 1, "Sing"): 0.02,
    ("Fin", "Ind", "Imp", 3, "Sing"): 0.03, ("Fin", "Imp", None, 2, "Sing"): 0.04,
}

# Divides a surface among lemmas that have no form of their own to estimate their frequency from.
POS_PRIOR = {"DET": 20, "ADP": 20, "CCONJ": 20, "SCONJ": 20, "PRON": 20, "NUM": 5, "ADV": 20, "INTJ": 0.5}

Progress = Callable[[str], None]


# --- regular conjugation -------------------------------------------------------------------------

_PERSONS = [(1, "Sing"), (2, "Sing"), (3, "Sing"), (1, "Plur"), (2, "Plur"), (3, "Plur")]
_ENDINGS = {
    ("Ind", "Pres"): {"ar": "o as a amos áis an", "er": "o es e emos éis en", "ir": "o es e imos ís en"},
    ("Ind", "Past"): {"ar": "é aste ó amos asteis aron", "er": "í iste ió imos isteis ieron"},
    ("Ind", "Imp"): {"ar": "aba abas aba ábamos abais aban", "er": "ía ías ía íamos íais ían"},
    ("Sub", "Pres"): {"ar": "e es e emos éis en", "er": "a as a amos áis an"},
    ("Sub", "Imp"): {"ar": "ara aras ara áramos arais aran", "er": "iera ieras iera iéramos ierais ieran"},
    ("Sub", "Imp-se"): {"ar": "ase ases ase ásemos aseis asen", "er": "iese ieses iese iésemos ieseis iesen"},
    ("Sub", "Fut"): {"ar": "are ares are áremos areis aren", "er": "iere ieres iere iéremos iereis ieren"},
    # attached to the whole infinitive
    ("Ind", "Fut"): {"ar": "é ás á emos éis án"},
    ("Cnd", None): {"ar": "ía ías ía íamos íais ían"},
}


def _regular(inf: str, verb_form: str, mood: str | None, tense: str | None, person: int | None,
             number: str | None, gender: str) -> list[str]:
    """The forms a fully regular verb would have in this slot, before spelling adjustments."""
    stem, cls = inf[:-2], inf[-2:].translate(UNACCENT)
    if cls not in ("ar", "er", "ir"):
        return []
    if verb_form == "Inf":
        return [inf]
    if verb_form == "Ger":
        return [stem + ("ando" if cls == "ar" else "iendo")]
    if verb_form == "Part":
        base = stem + ("ad" if cls == "ar" else "id")
        return [base + gender]
    if mood == "Imp":
        if person == 2 and number == "Sing":
            return [stem + ("a" if cls == "ar" else "e")]
        if person == 2:
            return [inf[:-1] + "d"]
        mood, tense = "Sub", "Pres"
    table = _ENDINGS.get((mood, tense))
    if table is None or person is None:
        return []
    endings = table.get(cls)
    ending = (endings or table.get("er") or table["ar"]).split()[_PERSONS.index((person, number or "Sing"))]
    root = inf.translate(UNACCENT) if (mood, tense) in (("Ind", "Fut"), ("Cnd", None)) else stem
    return [root + ending]


def _spell(form: str, inf: str) -> set[str]:
    """`form` plus the spellings Spanish orthography can require for it; accents are ignored."""
    stem, cls = inf[:-2], inf[-2:].translate(UNACCENT)
    out = {form}
    if form.startswith(stem) and len(form) > len(stem):
        end = form[len(stem):]
        first = end[0].translate(UNACCENT)
        swaps: list[tuple[str, str]] = []
        if first == "e":
            swaps = [("gu", "gü"), ("c", "qu"), ("g", "gu"), ("z", "c")]
        elif first in "ao" and cls != "ar":
            swaps = [("gu", "g"), ("qu", "c"), ("g", "j"), ("c", "z")]
        for old, new in swaps:
            if stem.endswith(old):
                out.add(stem[: -len(old)] + new + end)
                break
        if cls != "ar" and end.startswith("i"):
            after_vowel = stem[-1:] in "aeo" or (stem.endswith("u") and not stem.endswith(("gu", "qu")))
            if after_vowel and len(end) > 1 and end[1] in "eoéó":
                out.add(stem + "y" + end[1:])
            if stem.endswith(("ñ", "ll")) and len(end) > 1 and end[1] in "eoéó":
                out.add(stem + end[1:])
    return {f.translate(UNACCENT) for f in out}


def is_irregular(form: str, inf: str, verb_form: str, mood: str | None, tense: str | None,
                 person: int | None, number: str | None, clitic: bool = False) -> bool:
    gender = "o"
    if verb_form == "Part":
        for suffix in ("os", "as", "a", "o"):
            if form.endswith(suffix):
                gender = suffix
                break
    bases: set[str] = set()
    for regular in _regular(inf, verb_form, mood, tense, person, number, gender):
        bases |= _spell(regular, inf)
    if not bases:
        return False
    plain = form.translate(UNACCENT)
    if not clitic:
        return plain not in bases
    for base in bases:
        for cl in CLITICS:
            if plain == base + cl:
                return False
            # vámonos drops the s, sentaos drops the d
            if base.endswith("s") and cl.startswith(("nos", "se")) and plain == base[:-1] + cl:
                return False
            if base.endswith("d") and cl.startswith("os") and plain == base[:-1] + cl:
                return False
    return True


# --- Wiktionary parsing --------------------------------------------------------------------------


def _morph(tags: set[str], clitic: bool) -> tuple[str | None, str | None, str | None, int | None, str | None]:
    """(verb_form, mood, tense, person, number) for a verb row."""
    number = "Plur" if "plural" in tags else "Sing" if "singular" in tags else None
    if clitic:
        # object-* tags describe the pronoun; the remaining person and number tags describe the verb.
        if "infinitive" in tags:
            return "Inf", None, None, None, None
        if "gerund" in tags:
            return "Ger", None, None, None, None
    if "infinitive" in tags:
        return "Inf", None, None, None, None
    if "gerund" in tags:
        return "Ger", None, None, None, None
    if "participle" in tags:
        return "Part", None, None, None, number
    person = 1 if "first-person" in tags else 2 if "second-person" in tags else None
    if "third-person" in tags or "formal" in tags:
        person = 3
    if "conditional" in tags:
        return "Fin", "Cnd", None, person, number
    tense = None
    if "preterite" in tags:
        tense = "Past"
    elif "imperfect" in tags:
        tense = "Imp"
    elif "future" in tags:
        tense = "Fut"
    elif "present" in tags:
        tense = "Pres"
    if "imperative" in tags:
        return "Fin", "Imp", None, person, number
    if "subjunctive" in tags:
        return "Fin", "Sub", tense, person, number
    if tense:
        return "Fin", "Ind", tense, person, number
    if clitic:  # "dame" rows carry only the object tags: informal singular imperative
        return "Fin", "Imp", None, 2, "Sing"
    return None, None, None, person, number


def _verb_entry(form: str, inf: str, tags: set[str]) -> tuple[tuple, int]:
    clitic = "combined-form" in tags
    morph = _morph(tags, clitic)
    flags = 0
    verb_form, mood, tense, person, number = morph
    se = mood == "Sub" and tense == "Imp" and "imperfect-se" in tags
    if se or (mood == "Sub" and tense == "Fut") or tags & RARE_TAGS:
        flags |= RARE
    if verb_form and is_irregular(form, inf, verb_form, mood, "Imp-se" if se else tense, person, number,
                                  clitic):
        flags |= IRREGULAR
    return morph, flags


def _combined_tags(sense: dict) -> set[str]:
    """Verb tags that a "... combined with me" sense states only in its gloss."""
    gloss = " ".join(sense.get("glosses", []))
    head, found, _ = gloss.partition("combined with")
    if not found:
        return set()
    words = re.findall(r"[a-z-]+", head)
    known = {"infinitive", "gerund", "imperative", "formal", "singular", "plural", "first-person",
             "second-person", "third-person"}
    return {"combined-form"} | (known & set(words))


def _penalty(tags: set[str]) -> int:
    if tags & OLD:
        return 2
    if tags & REGIONS and "Spain" not in tags:
        return 1
    return 0


def _upos(entry: dict) -> str | None:
    upos = POS_MAP.get(entry.get("pos", ""))
    if upos == "CCONJ" and entry["word"].lower() in SUBORDINATORS:
        return "SCONJ"
    return upos


def _short_gloss(gloss: str) -> str | None:
    text = re.sub(r"\([^()]*\)", "", gloss)
    text = re.split(r"[;,:]", text)[0].strip().rstrip(".")
    return text if text and len(text.split()) <= 4 else None


def _entries(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


class _Builder:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.lemmas: dict[tuple[str, str], int] = {}
        self.morphs: dict[tuple, int] = {}
        self.penalty: dict[int, int] = {}  # best (lowest) sense penalty per lemma
        self.sense_counts: dict[int, int] = {}
        self.phrases: dict[str, str] = {}
        self.rows: list[tuple[str, int, int, int]] = []
        self.senses: list[tuple[int, int, int, str, str]] = []
        self.order = 0

    def lemma_id(self, lemma: str, pos: str) -> int:
        return self.lemmas.setdefault((lemma, pos), len(self.lemmas) + 1)

    def add_form(self, form: str, lemma_id: int, morph: tuple, flags: int) -> None:
        morph_id = self.morphs.setdefault(morph, len(self.morphs) + 1)
        self.rows.append((form.lower(), lemma_id, morph_id, flags))
        if len(self.rows) >= 50_000:
            self.flush()

    def flush(self) -> None:
        # Conjugation-table rows win over rows from form-of senses, which have poorer tags.
        self.db.executemany(
            "INSERT INTO raw VALUES (?,?,?,?) ON CONFLICT DO UPDATE SET flags = CASE "
            "WHEN excluded.flags & 4 THEN flags WHEN flags & 4 THEN excluded.flags "
            "ELSE flags & excluded.flags END",
            self.rows,
        )
        self.db.executemany("INSERT INTO raw_senses VALUES (?,?,?,?,?)", self.senses)
        self.rows.clear()
        self.senses.clear()

    def add(self, entry: dict) -> None:
        word = entry.get("word", "")
        upos = _upos(entry)
        if not upos or not word:
            return
        senses = entry.get("senses", [])
        if " " in word:
            self.add_phrase(word, upos, senses)
            return
        if not ALPHA.fullmatch(word) or (len(word) > 1 and word.isupper() and upos != "PROPN"):
            return
        conjugation = [f for f in entry.get("forms", []) if f.get("source") == "conjugation"]
        lemma, pronominal = word, False
        if upos == "VERB" and conjugation and word.endswith(("arse", "erse", "irse", "írse")):
            lemma, pronominal = word[:-2], True

        real = []
        for sense in senses:
            tags = set(sense.get("tags", []))
            targets = sense.get("form_of") or []
            if targets or "form-of" in tags:
                self.add_form_of(word, upos, sense, targets)
            elif sense.get("glosses"):
                real.append((sense, tags))
        if not real:
            return

        plain = [(s, t) for s, t in real if not (s.get("alt_of") or "alt-of" in t)]
        real = plain or real
        lemma_id = self.lemma_id(lemma, upos)
        self.sense_counts[lemma_id] = self.sense_counts.get(lemma_id, 0) + len(real)
        best = min(2 if "name of the Latin" in s["glosses"][-1] else _penalty(t) for s, t in real)
        self.penalty[lemma_id] = min(best, self.penalty.get(lemma_id, best))
        for sense, tags in real:
            if pronominal:
                tags = tags | {"reflexive"}
            self.order += 1
            penalty = 2 if "letter" in sense["glosses"][-1] and "name of the" in sense["glosses"][-1].lower() \
                else _penalty(tags)
            self.senses.append((lemma_id, penalty, self.order, sense["glosses"][-1],
                                json.dumps(sorted(tags), ensure_ascii=False)))

        if upos == "VERB" and conjugation:
            self.add_conjugation(lemma, lemma_id, conjugation)
        else:
            number = None
            self.add_form(word, lemma_id, (None, None, None, None, number), 0)
            for item in entry.get("forms", []):
                form, tags = item.get("form", ""), set(item.get("tags", []))
                if ALPHA.fullmatch(form) and not tags & {"table-tags", "inflection-template", "class"}:
                    number = "Plur" if "plural" in tags else "Sing" if "singular" in tags else None
                    # Same stem only: "padre" lists "madre" as its feminine, which is another word.
                    inflected = "plural" in tags or "feminine" in tags
                    if inflected and best < 2 and form[:2].lower() == word[:2].lower():
                        self.add_form(form, lemma_id, (None, None, None, None, number), 0)

    def add_conjugation(self, inf: str, lemma_id: int, rows: list[dict]) -> None:
        for item in rows:
            form, tags = item.get("form", ""), set(item.get("tags", []))
            if tags & {"table-tags", "inflection-template", "class", "with-voseo", "vos-form", "negative"}:
                continue
            parts = form.split(" ")
            if len(parts) == 2 and parts[0] in REFLEXIVE_PRONOUNS:
                form = parts[1]  # "me quejo" -> "quejo"
            if not ALPHA.fullmatch(form):
                continue
            morph, flags = _verb_entry(form.lower(), inf, tags)
            if morph[0]:
                self.add_form(form, lemma_id, morph, flags)

    def add_form_of(self, word: str, upos: str, sense: dict, targets: list[dict]) -> None:
        tags = set(sense.get("tags", []))
        if "with-voseo" in tags or any("voseo" in g for g in sense.get("glosses", [])):
            return
        for target in targets:
            # Some targets read "dar combined with indirect object le/les and ...".
            lemma = target.get("word", "").partition(" combined")[0].strip()
            if upos == "VERB" and lemma.endswith(("arse", "erse", "irse", "írse")):
                lemma = lemma[:-2]
            if not ALPHA.fullmatch(lemma):
                continue
            if upos == "VERB":
                morph, flags = _verb_entry(word.lower(), lemma, tags | _combined_tags(sense))
                if not morph[0]:
                    morph = (None,) * 5
            else:
                number = "Plur" if "plural" in tags else "Sing" if "singular" in tags else None
                morph, flags = (None, None, None, None, number), 0
            self.add_form(word, self.lemma_id(lemma, upos), morph, flags | FROM_SENSE)

    def add_phrase(self, word: str, upos: str, senses: list[dict]) -> None:
        words = word.lower().split(" ")
        if upos == "PROPN" or not 2 <= len(words) <= 5 or not all(ALPHA.fullmatch(w) for w in words):
            return
        if word != word.lower() or all(w in FUNCTION_WORDS for w in words):
            return
        usable = []
        for sense in senses:
            tags = set(sense.get("tags", []))
            if sense.get("form_of") or sense.get("alt_of") or tags & {"form-of", "alt-of"}:
                continue
            short = sense.get("glosses") and _short_gloss(sense["glosses"][-1])
            if short:
                usable.append((_penalty(tags), short))
        if usable:
            penalty, short = min(usable, key=lambda u: u[0])
            if penalty == 0:
                self.phrases.setdefault(" ".join(words), short)


# --- frequencies ---------------------------------------------------------------------------------


def _slot_weight(pos: str, form: str, lemma: str, morph: tuple, flags: int) -> float:
    if flags & RARE:
        return 0.001
    verb_form, _, _, _, number = morph
    if pos == "VERB":
        if verb_form == "Inf":
            weight = 0.22 if form == lemma else 0.008
        elif verb_form == "Ger":
            weight = 0.04 if form.endswith("ndo") else 0.005
        elif verb_form == "Part":
            weight = 0.08 if number != "Plur" else 0.01
        elif verb_form == "Fin":
            weight = VERB_SLOTS.get(morph, 0.008)
        else:
            weight = 0.01
    elif pos == "NOUN":
        weight = 0.25 if number == "Plur" else 0.75
    elif pos == "ADJ":
        weight = 0.4 if form == lemma else 0.2
    else:
        weight = 1.0
    return weight


def _read_freq(path: Path, db: sqlite3.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            word, _, number = line.strip().rpartition(" ")
            if not ALPHA.fullmatch(word) or not number.isdigit():
                continue
            word = word.lower()
            count = int(number)
            if count >= MIN_SURFACE_COUNT or db.execute("SELECT 1 FROM raw WHERE form = ?", (word,)).fetchone():
                counts[word] = counts.get(word, 0) + count
    return counts


def _split_counts(db: sqlite3.Connection, builder: _Builder, counts: dict[str, int], rounds: int = 4) -> list:
    """Share each surface's count among its lemmas with a few rounds of expectation maximization.

    A lemma's size is first estimated from the surfaces only it has ("casar": casarme, casaré). A lemma
    with none ("casa") starts from what the others are not expected to use of its own surface.
    """
    info = {i: key for key, i in builder.lemmas.items()}
    morphs = {i: key for key, i in builder.morphs.items()}
    candidates: dict[str, dict[int, float]] = {}
    for form, lemma_id, morph_id, flags in db.execute("SELECT form, lemma_id, morph_id, flags FROM raw"):
        if form not in counts:
            continue
        lemma, pos = info[lemma_id]
        weight = _slot_weight(pos, form, lemma.lower(), morphs[morph_id], flags)
        if form == lemma.lower():
            weight *= 1.5
        slots = candidates.setdefault(form, {})
        slots[lemma_id] = min(1.5, slots.get(lemma_id, 0.0) + weight)

    # Lemmas with only regional or obsolete senses, or none at all, should not attract counts.
    trust = [0.0] * (len(builder.lemmas) + 1)
    for i in info:
        trust[i] = {0: 1.0, 1: 0.1, 2: 0.02}[builder.penalty.get(i, 2)]

    own_count = [0.0] * len(trust)
    own_weight = [0.0] * len(trust)
    for form, slots in candidates.items():
        common = [i for i in slots if info[i][1] != "PROPN"]
        if common:
            for i in [i for i in slots if info[i][1] == "PROPN"]:
                del slots[i]
        verbs = [i for i in slots if info[i][1] == "VERB"]
        for i in slots:
            lemma, pos = info[i]
            # "puede" is hardly ever the interjection, "comer" hardly ever the noun.
            if verbs and (pos == "INTJ" or (pos == "NOUN" and any(info[v][0] == lemma == form for v in verbs))):
                slots[i] = 0.02
        if len(slots) == 1:
            ((i, p),) = slots.items()
            if p > 0.001:
                own_count[i] += counts[form]
                own_weight[i] += p

    # A stray own form (a rare spelling variant) says nothing about a lemma as common as "casa".
    for i, (lemma, _) in info.items():
        if own_count[i] < 0.02 * counts.get(lemma.lower(), 0):
            own_count[i] = 0.0

    weights = [trust[i] * own_count[i] / max(own_weight[i], 0.4) if own_count[i] else 0.0
               for i in range(len(trust))]
    leftover = [0.0] * len(trust)
    for form, slots in candidates.items():
        unknown = {
            i: p * trust[i] * POS_PRIOR.get(info[i][1], 1.0) * min(8, builder.sense_counts.get(i, 1))
            for i, p in slots.items() if not own_count[i]
        }
        if not unknown:
            continue
        rest = max(counts[form] * 0.02, counts[form] - sum(weights[i] * p for i, p in slots.items()))
        norm = sum(unknown.values())
        for i, score in unknown.items():
            leftover[i] += rest * score / norm / max(slots[i], 0.15)
    for i in info:
        if not own_count[i]:
            weights[i] = leftover[i]

    totals = weights
    for _ in range(rounds):
        totals = [0.0] * len(trust)
        for form, slots in candidates.items():
            scores = {i: weights[i] * p * trust[i] for i, p in slots.items()}
            norm = sum(scores.values())
            if norm > 0:
                for i, score in scores.items():
                    totals[i] += counts[form] * score / norm
        weights = totals
    return totals


# --- build ---------------------------------------------------------------------------------------


def _download(url: str, dest: Path, progress: Progress) -> Path:
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "spanglisher-lexicon-build"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    progress(f"downloading {url}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            mode = "ab" if response.status == 206 else "wb"
            length = response.headers.get("Content-Length")
            with open(part, mode) as handle:
                before = handle.tell()
                shutil.copyfileobj(response, handle, 1 << 20)
                if length and handle.tell() - before < int(length):  # a closed connection is no error
                    raise OSError(f"the download of {url} stopped early")
    except urllib.error.HTTPError as error:
        if error.code != 416:  # 416: the partial file is already complete
            raise
    os.replace(part, dest)
    return dest


def _download_freq(folder: Path, progress: Progress) -> Path:
    for url in FREQ_URLS[:-1]:
        try:
            return _download(url, folder / url.rsplit("/", 1)[1], progress)
        except OSError as error:
            progress(f"download failed ({error}), trying the next list")
    return _download(FREQ_URLS[-1], folder / FREQ_URLS[-1].rsplit("/", 1)[1], progress)


def _hand_phrases() -> dict[str, str]:
    path = RESOURCES / "phrases.tsv"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            phrase, _, gloss = line.partition("\t")
            out[phrase.strip().lower()] = gloss.strip()
    return out


SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE lemmas(id INTEGER PRIMARY KEY, lemma TEXT, pos TEXT, count REAL, zipf REAL, rank INTEGER);
CREATE TABLE morphs(id INTEGER PRIMARY KEY, verb_form TEXT, mood TEXT, tense TEXT, person INTEGER,
                    number TEXT);
CREATE TABLE forms(form TEXT, lemma_id INTEGER, morph_id INTEGER, flags INTEGER,
                   PRIMARY KEY(form, lemma_id, morph_id)) WITHOUT ROWID;
CREATE TABLE senses(lemma_id INTEGER, ord INTEGER, gloss TEXT, tags TEXT,
                    PRIMARY KEY(lemma_id, ord)) WITHOUT ROWID;
CREATE TABLE freq(surface TEXT PRIMARY KEY, count INTEGER, rank INTEGER, zipf REAL) WITHOUT ROWID;
CREATE TABLE phrases(phrase TEXT PRIMARY KEY, gloss TEXT) WITHOUT ROWID;
CREATE TEMP TABLE raw(form TEXT, lemma_id INTEGER, morph_id INTEGER, flags INTEGER,
                      PRIMARY KEY(form, lemma_id, morph_id)) WITHOUT ROWID;
CREATE TEMP TABLE raw_senses(lemma_id INTEGER, penalty INTEGER, ord INTEGER, gloss TEXT, tags TEXT);
"""


@contextmanager
def _one_build(out: Path, progress: Progress) -> Iterator[None]:
    """One build of `out` at a time, whatever the process. The lock file stays where it is."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_name(out.name + ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            progress("another build of the dictionary is running; waiting for it")
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def build(out: Path, *, kaikki: str | Path | None = None, freq: str | Path | None = None,
          progress: Progress = print) -> None:
    out = Path(out)
    with _one_build(out, progress):
        _build(out, kaikki, freq, progress)


def build_if_missing(out: Path, *, progress: Progress = print) -> None:
    """For `serve`: build a dictionary that is not there, then delete the downloads, which are large."""
    out = Path(out)
    with _one_build(out, progress):
        if out.is_file():
            return
        try:
            _build(out, None, None, progress)
        except (EOFError, zlib.error, gzip.BadGzipFile, json.JSONDecodeError, UnicodeDecodeError):
            _delete_downloads(out.parent)  # a broken download would fail every time
            raise
        _delete_downloads(out.parent)


def _delete_downloads(folder: Path) -> None:
    for url in (KAIKKI_URL, *FREQ_URLS):
        name = url.rsplit("/", 1)[1]
        (folder / name).unlink(missing_ok=True)
        (folder / f"{name}.part").unlink(missing_ok=True)


def _build(out: Path, kaikki: str | Path | None, freq: str | Path | None, progress: Progress) -> None:
    if kaikki is None:
        kaikki = _download(KAIKKI_URL, out.parent / KAIKKI_URL.rsplit("/", 1)[1], progress)
    if freq is None:
        freq = _download_freq(out.parent, progress)

    tmp = out.with_name(out.name + ".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    try:
        db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-40000;")
        db.executescript(SCHEMA)
        builder = _Builder(db)
        for number, entry in enumerate(_entries(Path(kaikki)), 1):
            builder.add(entry)
            if number % 100_000 == 0:
                progress(f"read {number} dictionary entries")
        builder.flush()
        _finish(db, builder, Path(freq), progress)
        db.commit()
    finally:
        db.close()
    with open(tmp, "rb") as handle:
        os.fsync(handle.fileno())  # written without syncing: on disk before it takes the name
    os.replace(tmp, out)
    progress(f"wrote {out}")


def _finish(db: sqlite3.Connection, builder: _Builder, freq: Path, progress: Progress) -> None:
    progress("indexing forms")
    db.execute(
        "DELETE FROM raw WHERE flags & 4 AND EXISTS (SELECT 1 FROM raw r WHERE r.form = raw.form "
        "AND r.lemma_id = raw.lemma_id AND NOT r.flags & 4)"
    )
    db.execute("INSERT INTO forms SELECT form, lemma_id, morph_id, flags & 3 FROM raw")
    db.executemany("INSERT INTO morphs VALUES (?,?,?,?,?,?)",
                   [(i, *m) for m, i in builder.morphs.items()])
    db.execute("CREATE INDEX temp.raw_senses_order ON raw_senses(lemma_id, penalty, ord)")
    db.execute(
        "INSERT INTO senses SELECT lemma_id, ROW_NUMBER() OVER "
        "(PARTITION BY lemma_id ORDER BY penalty, ord), gloss, tags FROM raw_senses"
    )

    progress("counting frequencies")
    counts = _read_freq(freq, db)
    total = sum(counts.values()) or 1

    def zipf(count: float) -> float:
        return max(0.0, math.log10(count / total * 1e9)) if count > 0 else 0.0

    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    db.executemany("INSERT INTO freq VALUES (?,?,?,?)",
                   ((w, c, rank, zipf(c)) for rank, (w, c) in enumerate(ordered, 1)))
    shares = _split_counts(db, builder, counts)
    ranked = sorted(
        (i for (lemma, pos), i in builder.lemmas.items()
         if pos != "PROPN" and len(lemma) > 1 and lemma.islower() and shares[i] >= 0.5),
        key=lambda i: -shares[i],
    )
    ranks = {i: rank for rank, i in enumerate(ranked, 1)}
    db.executemany(
        "INSERT INTO lemmas VALUES (?,?,?,?,?,?)",
        ((i, lemma, pos, shares[i], zipf(shares[i]), ranks.get(i))
         for (lemma, pos), i in builder.lemmas.items()),
    )

    hand = _hand_phrases()
    db.executemany("INSERT INTO phrases VALUES (?,?)", {**builder.phrases, **hand}.items())
    db.execute("CREATE INDEX lemmas_lemma ON lemmas(lemma, pos)")
    db.execute("CREATE INDEX lemmas_rank ON lemmas(rank)")
    db.execute("CREATE INDEX lemmas_zipf ON lemmas(zipf)")
    db.executemany("INSERT INTO meta VALUES (?,?)", [
        ("built", date.today().isoformat()),
        ("total_count", str(total)),
        ("dictionary_source", f"English Wiktionary via kaikki.org, {KAIKKI_URL}"),
        ("dictionary_license", "CC BY-SA 4.0 (Wiktionary contributors)"),
        ("frequency_source", "OpenSubtitles 2018 word list, github.com/hermitdave/FrequencyWords"),
        ("frequency_license", "CC BY-SA 4.0 (Hermit Dave)"),
    ])
