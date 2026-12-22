"""Short English glosses that match the Spanish form, and a lenient check of glosses from the LLM."""

from __future__ import annotations

import re
import weakref

from lemminflect import getAllInflections, getAllLemmas, getInflection

from .models import Morph, Unit

MAX_WORDS = 3
_VERB_POS = ("VERB", "AUX")
_ARTICLES = {"a", "an", "the"}
_PLACEHOLDERS = {"someone", "something", "somebody", "someone's", "somebody's"}
_QUALIFIERS = {"in", "as", "for", "with", "by", "of", "on", "at", "to", "from", "or", "and"}
_DANGLING = _QUALIFIERS | _ARTICLES | {"be"}
_LEADING_ADVERBS = {"just", "really", "already", "still", "also", "only", "never", "always", "nearly"}

# Where lemminflect's first choice is rare, regional or wrong for a gloss.
_VERB_OVERRIDES = {
    ("bid", "VBD"): "bid", ("cost", "VBD"): "cost", ("dive", "VBD"): "dived", ("fit", "VBN"): "fit",
    ("fly", "VBD"): "flew", ("get", "VBN"): "got", ("hang", "VBD"): "hung", ("light", "VBD"): "lit",
    ("light", "VBN"): "lit", ("quit", "VBN"): "quit", ("shine", "VBD"): "shone", ("wake", "VBD"): "woke",
    ("wake", "VBN"): "woken", ("weave", "VBD"): "wove", ("tie", "VBG"): "tying",
}
def _set(words: str) -> frozenset[str]:
    return frozenset(words.split())


_PLURALS = {"person": "people", "fish": "fish", "life": "lives", "leaf": "leaves", "half": "halves"}
_MASS_NOUNS = _set(
    "advice air attention behavior behaviour blood bread courage equipment evidence fear fun furniture "
    "gossip hair health help homework housework information knowledge love luck luggage milk money music "
    "nonsense patience peace pollution progress rain research rubbish silence snow software stuff traffic "
    "trash garbage water weather work news"
)
_PLURAL_ONLY = _set(
    "people clothes glasses scissors pants trousers jeans shorts thanks news goods remains surroundings "
    "police cattle belongings pyjamas pajamas stairs headphones binoculars outskirts savings earnings "
    "regards congratulations odds arms manners"
)
# Spanish plurals that English often renders with a singular.
_SPANISH_PLURAL_ONLY = _set(
    "vacaciones gafas tijeras pantalones noticias deberes ganas gracias afueras alrededores celos modales "
    "bienes ahorros escaleras bragas calzoncillos ánimos narices espaldas buenos buenas"
)

# Senses the dictionary lists first are long or unusual for these (lemma, pronominal).
_PRIMARY = {
    ("ser", False): "be", ("estar", False): "be", ("haber", False): "have", ("querer", False): "want",
    ("poder", False): "can", ("llamar", False): "call", ("contar", False): "tell",
    ("deber", False): "must", ("llevar", False): "take", ("quedar", False): "stay",
    ("gustar", False): "like", ("esperar", False): "wait", ("dar", True): "give oneself",
    ("quedar", True): "stay", ("ir", True): "leave", ("poner", True): "become",
    ("meter", True): "get into", ("llamar", True): "be called", ("casar", True): "get married",
    ("volver", True): "turn around", ("callar", True): "shut up", ("encantar", False): "love",
    ("preocupar", True): "worry",
}
# The same for other words, where the first sense misleads or there is none.
_PRIMARY_WORDS = {
    ("tierra", "NOUN"): "land", ("peor", "ADJ"): "worse", ("mayor", "ADJ"): "older",
    ("menor", "ADJ"): "younger", ("lío", "NOUN"): "mess", ("caña", "NOUN"): "small beer",
    ("móvil", "NOUN"): "mobile phone",
}
_POINTER = re.compile(r"^(?:alternative (?:form|spelling)|synonym|apocopic form) of (\w+)", re.IGNORECASE)
_EXISTENTIAL = {
    "hay": "there is", "había": "there was", "hubo": "there was", "habrá": "there will be",
    "habría": "there would be", "haya": "there is", "hubiera": "there were", "hubiese": "there were",
}
_OLD_TAGS = {"obsolete", "archaic", "dated", "rare", "historical"}
_REGION_TAGS = {
    "Latin-America", "Mexico", "Argentina", "Chile", "Colombia", "Peru", "Venezuela", "Cuba", "Uruguay",
    "Paraguay", "Bolivia", "Ecuador", "Guatemala", "Honduras", "El-Salvador", "Nicaragua", "Costa-Rica",
    "Panama", "Dominican-Republic", "Puerto-Rico", "Central-America", "South-America", "Caribbean",
    "Rioplatense", "Andes", "Philippines", "US", "Louisiana", "New-Mexico", "North-America",
}
_COARSE_TAGS = {"vulgar", "slang", "derogatory", "offensive"}
_REFLEXIVE_TAGS = {"reflexive", "pronominal", "reciprocal"}
_PLAIN_TAGS = {"transitive", "intransitive", "ambitransitive"}
_FORM_OF = re.compile(
    r"^(inflection|plural|feminine|masculine|singular|gerund|past participle|compound|alternative|"
    r"synonym|misspelling|obsolete|apocopic)\b.* of\b|^used |^see ", re.IGNORECASE)

_PHRASES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


# --- shortening ----------------------------------------------------------------------------------


def shorten(sense: str, *, verb: bool = False) -> str:
    """A Wiktionary gloss cut to 1 to 3 words: first alternative, no parentheticals or leading articles."""
    text = sense
    while True:
        text, found = re.subn(r"\([^()]*\)|\[[^\[\]]*\]", " ", text)
        if not found:
            break
    parts = [p for p in re.split(r"[;,:/]| - | – | — ", text) if p.strip(" .!?\"“”'")]
    words = parts[0].strip(" .!?\"“”'").split() if parts else []
    if verb and len(words) > 1 and words[0].lower() == "to":
        words = words[1:]
    while len(words) > 1 and words[0].lower() in _ARTICLES:
        words = words[1:]
    if len(words) > MAX_WORDS:
        words = [w for w in words if w.lower() not in _PLACEHOLDERS]
        cut = next((i for i, w in enumerate(words) if i and w.lower() in _QUALIFIERS
                    and words[i - 1].lower() != "not"), None)
        if cut and len(words) > MAX_WORDS:
            words = words[:cut]
    return " ".join(_trim(words))


def _trim(words: list[str]) -> list[str]:
    """At most MAX_WORDS words, without a dangling article or preposition after a cut."""
    if len(words) > MAX_WORDS:
        words = [w for i, w in enumerate(words) if not i or w.lower() not in _ARTICLES]
    if len(words) <= MAX_WORDS:
        return words
    words = words[:MAX_WORDS]
    while len(words) > 1 and words[-1].lower() in _DANGLING:
        words = words[:-1]
    return words


# --- inflection ----------------------------------------------------------------------------------


def _inflection(word: str, tag: str) -> str:
    if (word, tag) in _VERB_OVERRIDES:
        return _VERB_OVERRIDES[word, tag]
    forms = getInflection(word, tag)
    return forms[0] if forms else word


def _is_base_verb(word: str) -> bool:
    return word in ("be", "have", "can", "must") or word in getAllLemmas(word, upos="VERB").get("VERB", ())


def _person(morph: Morph) -> tuple[int, str]:
    return morph.person or 3, morph.number or "Sing"


def _past(head: str, words: list[str], morph: Morph) -> list[str]:
    if head == "be":
        return ["was" if _person(morph) in ((1, "Sing"), (3, "Sing")) else "were"]
    if head == "can":
        return ["could"]
    if head == "must":
        return ["had", "to"]
    if head == "lie" and words[1:2] and words[1] in ("down", "back"):
        return ["lay"]
    return [_inflection(head, "VBD")]


def _present(head: str, morph: Morph) -> list[str]:
    person, number = _person(morph)
    third = person == 3 and number == "Sing"
    if head == "be":
        return ["is" if third else "am" if (person, number) == (1, "Sing") else "are"]
    if head in ("can", "must"):
        return [head]
    return [_inflection(head, "VBZ") if third else head]


def _inflect_verb(words: list[str], morph: Morph) -> list[str]:
    negated = words[:2] == ["not", "to"] or words[:1] == ["not"]
    if negated:
        words = words[2:] if words[:2] == ["not", "to"] else words[1:]
    at = 1 if len(words) > 1 and words[0] in _LEADING_ADVERBS else 0
    if not words or not _is_base_verb(words[at]):
        return (["not"] if negated else []) + words
    before, head, after = words[:at], words[at], words[at + 1:]
    base = before + [head] + after

    def with_head(new: list[str]) -> list[str]:
        return before + new + after

    form, mood, tense = morph.verb_form, morph.mood, morph.tense
    if form == "Inf":
        return ["not", "to", *base] if negated else ["to", *base]
    if form in ("Ger", "Part"):
        inflected = with_head([_inflection(head, "VBG" if form == "Ger" else "VBN")])
        return ["not", *inflected] if negated else inflected
    if form != "Fin":
        return ["not", "to", *base] if negated else base
    if mood == "Cnd":
        if head in ("can", "must"):
            return with_head(["could" if head == "can" else "should"])
        return ["wouldn't" if negated else "would", *base]
    if mood == "Ind" and tense == "Fut":
        if head == "can":
            return with_head(["will", "be", "able"])
        return ["won't" if negated else "will", *base]
    if mood == "Imp":
        return ["don't", *base] if negated else base
    if (mood == "Ind" and tense in ("Past", "Imp")) or (mood == "Sub" and tense == "Imp"):
        if negated:
            return ["didn't", *base]
        if mood == "Sub" and head == "be":
            return with_head(["were"])
        return with_head(_past(head, words[at:], morph))
    if mood == "Ind" and tense == "Pres":
        person, number = _person(morph)
        if negated:
            return ["doesn't" if (person, number) == (3, "Sing") else "don't", *base]
        return with_head(_present(head, morph))
    return ["don't", *base] if negated else base


def _agree_reflexives(words: list[str], morph: Morph) -> list[str]:
    """"give oneself" reads better as "gave ourselves" when the person is known."""
    key = (morph.person, morph.number)
    reflexive = {(1, "Sing"): "myself", (2, "Sing"): "yourself", (1, "Plur"): "ourselves",
                 (2, "Plur"): "yourselves", (3, "Plur"): "themselves"}.get(key)
    possessive = {(1, "Sing"): "my", (2, "Sing"): "your", (1, "Plur"): "our", (2, "Plur"): "your",
                  (3, "Plur"): "their"}.get(key)
    return [reflexive if reflexive and w == "oneself" else possessive if possessive and w == "one's" else w
            for w in words]


def _plural(words: list[str]) -> list[str]:
    at = words.index("of") - 1 if "of" in words[1:] else len(words) - 1
    head = words[at]
    if head in _MASS_NOUNS or head in _PLURAL_ONLY or not head.isalpha():
        return words
    lemmas = getAllLemmas(head, upos="NOUN").get("NOUN", ())
    if lemmas and head not in lemmas:  # already plural
        return words
    return words[:at] + [_PLURALS.get(head) or _inflection(head, "NNS")] + words[at + 1:]


def _is_verbal(unit: Unit) -> bool:
    return unit.morph.verb_form is not None and (unit.pos in _VERB_POS or unit.kind == "phrase")


def inflect_gloss(sense: str, unit: Unit) -> str:
    """The dictionary `sense` in the form of the Spanish unit: "to come" for "vendrán" is "will come"."""
    if _is_verbal(unit):
        words = shorten(sense, verb=True).split()
        if not words:
            return ""
        out = _agree_reflexives(_inflect_verb(words, unit.morph), unit.morph)
        if len(out) > MAX_WORDS and out[0] == "to":
            out = out[1:]
        return " ".join(_trim(out))
    words = shorten(sense).split()
    if words and unit.pos == "NOUN" and unit.morph.number == "Plur":
        words = _plural(words)
    return " ".join(_trim(words))


# --- dictionary fallback -------------------------------------------------------------------------


def _sense_penalty(tags: set[str], gloss: str, pronominal: bool) -> int:
    penalty = 0
    if tags & _OLD_TAGS or _FORM_OF.search(gloss):
        penalty += 100
    if tags & _REGION_TAGS and "Spain" not in tags:
        penalty += 50
    if tags & _COARSE_TAGS:
        penalty += 20
    if pronominal:
        if tags & _REFLEXIVE_TAGS:
            penalty -= 10
    elif tags & _REFLEXIVE_TAGS and not tags & _PLAIN_TAGS:
        penalty += 10
    return penalty


def dictionary_gloss(lexicon, unit: Unit) -> str:
    """The best dictionary sense, 1 to 3 words, inflected. Empty when the dictionary has nothing."""
    if unit.pos == "PROPN" or unit.surface.isdigit():
        return unit.surface
    verb = _is_verbal(unit)
    if unit.kind == "phrase":
        phrases = _PHRASES.get(lexicon)
        if phrases is None:
            phrases = _PHRASES[lexicon] = lexicon.phrases()
        return inflect_gloss(phrases.get(unit.dictionary_form, ""), unit)
    pronominal = verb and unit.dictionary_form != unit.lemma
    existential = _EXISTENTIAL.get(unit.surface.lower())
    if existential and unit.lemma == "haber" and unit.skip_reason != "function":
        return existential
    primary = _PRIMARY.get((unit.lemma, pronominal)) if verb else _PRIMARY_WORDS.get((unit.lemma, unit.pos))
    if primary:
        return inflect_gloss(primary, unit)
    senses = lexicon.senses(unit.lemma, unit.pos) or lexicon.senses(unit.lemma)
    if senses and all(_POINTER.match(s.gloss) for s in senses):  # "quizás": alternative form of quizá
        target = _POINTER.match(senses[0].gloss).group(1)
        senses = lexicon.senses(target, unit.pos) or senses
    if not senses:
        return ""
    ranked = sorted(senses, key=lambda s: _sense_penalty(set(s.tags), s.gloss, pronominal))
    best_penalty = _sense_penalty(set(ranked[0].tags), ranked[0].gloss, pronominal)
    for sense in ranked:
        if _sense_penalty(set(sense.tags), sense.gloss, pronominal) > best_penalty:
            break
        # a sense that fits without cutting beats a longer one of the same rank
        whole = re.sub(r"\([^()]*\)", "", sense.gloss)
        first = re.split(r"[;,:/]", whole)[0].split()
        if len([w for w in first if w.lower() not in {"to", *_ARTICLES}]) <= MAX_WORDS:
            return inflect_gloss(sense.gloss, unit)
    return inflect_gloss(ranked[0].gloss, unit)


# --- validation of LLM glosses -------------------------------------------------------------------

_MODALS = {"can", "could", "may", "might", "must", "should", "would", "ought", "need", "let's", "let"}
_SKIPPED_BEFORE_VERB = {
    "i", "you", "he", "she", "it", "we", "they", "there", "to", "not", "do", "please", "then", "so",
} | _LEADING_ADVERBS
_CONTRACTIONS = ((r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"n't\b", " not"),
                 (r"'ll\b", " will"), (r"'m\b", " am"), (r"'re\b", " are"),  # "'d" is "had" or "would"
                 (r"'ve\b", " have"), (r"\b(i)t's\b", r"\1t is"))


def _verb_tags(word: str) -> set[str]:
    names = {"VB": "base", "VBP": "base", "VBD": "past", "VBN": "part", "VBZ": "3sg", "VBG": "ger"}
    tags = set()
    for lemma in getAllLemmas(word).get("VERB", ()):
        for tag, forms in getAllInflections(lemma, upos="VERB").items():
            if word in forms and tag in names:
                tags.add(names[tag])
    return tags


def _verb_matches(words: list[str], morph: Morph) -> bool:
    will = bool({"will", "shall", "gonna"} & set(words))
    perfect = bool({"have", "has"} & set(words))
    head = next((w for w in words if w not in _SKIPPED_BEFORE_VERB), words[0])
    modal = head in _MODALS
    tags = set() if modal or head in ("will", "shall") else _verb_tags(head)
    past_only = bool(tags) and not tags & {"base", "3sg", "ger"} and not perfect
    third_only = bool(tags) and not tags & {"base", "past", "part"} and "3sg" in tags
    mood, tense = morph.mood, morph.tense
    if morph.verb_form in ("Inf", "Ger", "Part"):
        if morph.verb_form == "Part":
            return not (will or third_only)
        return not (will or past_only or third_only)
    if morph.verb_form != "Fin" or mood == "Sub":
        return True
    if mood == "Imp":
        return not (will or past_only or third_only)
    if mood == "Cnd":
        return not (will or past_only)
    if tense == "Fut":
        return not (past_only or "would" in words)
    if tense in ("Past", "Imp"):
        if will:
            return False
        if "would" in words:
            return tense == "Imp"  # habitual: "would give"
        if modal or perfect or {"was", "were", "had", "did", "used"} & set(words):
            return True
        return not tags or "past" in tags
    if tense == "Pres":
        if past_only:
            return False
        return not (third_only and (morph.person in (1, 2) or morph.number == "Plur"))
    return True


def _noun_matches(words: list[str], unit: Unit) -> bool:
    head = words[words.index("of") - 1 if "of" in words[1:] else -1]
    if head in _MASS_NOUNS or head in _PLURAL_ONLY or unit.surface.lower() in _SPANISH_PLURAL_ONLY:
        return True
    lemmas = getAllLemmas(head, upos="NOUN").get("NOUN", ())
    if not lemmas:
        return True
    if unit.morph.number == "Plur":
        return head not in lemmas or head in getInflection(head, "NNS")
    return head in lemmas or unit.morph.number is None


def gloss_matches_form(gloss: str, unit: Unit) -> bool:
    """False only for a clear tense or number clash with the Spanish form."""
    text = gloss.lower().replace("’", "'")
    for pattern, replacement in _CONTRACTIONS:
        text = re.sub(pattern, replacement, text)
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    if not words:
        return True
    if _is_verbal(unit):
        return _verb_matches(words, unit.morph)
    if unit.pos == "NOUN" and unit.kind == "word":
        return _noun_matches(words, unit)
    return True
