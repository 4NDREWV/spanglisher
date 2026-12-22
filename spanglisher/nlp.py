"""Turn cues into tokens and glossable units.

The lexicon (Wiktionary) is the authority on lemmas and morphology. The small spaCy model mis-tags
colloquial and `vosotros` verbs ("vais" as a participle, "Vámonos" as a noun), so its part of speech is
only one vote beside simple context rules, and its lemma is used for unknown words only.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import difficulty
from .models import BundleCue, Cue, Morph, Token, Unit

SPACY_MODEL = "es_core_news_sm"
MERGE_GAP_MS = 1500  # an unfinished sentence continues into the next cue across a shorter pause
FREQUENT_RANK = 150  # lemmas this common are never glossed, unless the verb form is hard
MAX_SENTENCE_TOKENS = 80  # unpunctuated subtitles must not merge into one endless sentence
_HAND_PHRASES = Path(__file__).parent / "resources" / "phrases.tsv"

_LETTER = r"(?:[^\W\d_]|[\u0300-\u036f])"
_TOKEN = re.compile(rf"\d+(?:[.,:]\d+)*(?:%|[ºª°])?|{_LETTER}+(?:['’-]{_LETTER}+)*|\.\.\.|…|[^\w\s]|_")
_ENDERS = {".", "…", "...", "?", "!"}
_CLOSERS = {'"', "”", "»", "'", "’", ")", "]"}
_DASHES = {"-", "–", "—"}
_UNACCENT = str.maketrans("áéíóú", "aeiou")


def _set(words: str) -> frozenset[str]:
    return frozenset(words.split())


_ABBREVIATIONS = _set("sr sra srta sres dr dra ud uds vd vds etc pág núm av")
_NUMBERS = _set(
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis "
    "diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco "
    "veintiséis veintisiete veintiocho veintinueve treinta cuarenta cincuenta sesenta setenta ochenta "
    "noventa cien ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos "
    "ochocientos novecientos mil"
)
_INTERJECTIONS = _set(
    "ah eh oh uh ay uy ups ja je ji ey hey bah puaj guau wow shh shhh chist mmm hmm ejem ajá hala olé huy "
    "ostras jolín jolines caray caramba buah uf uff puf pff hola adiós chao ok okay"
)
# Interjections only when they stand alone.
_ALONE_INTERJECTIONS = _set("perdón joder hostia hostias sí no bueno claro hombre vamos silencio socorro")
_TITLES = _set(
    "señor señora señorita don doña capitán capitana doctor doctora padre madre papá mamá rey reina jefe "
    "jefa tío tía hijo hija abuelo abuela profesor profesora agente sargento teniente general dios"
)

_CLITICS = _set("me te se nos os lo la los las le les")
_ONLY_CLITICS = _set("me te se nos os le les")
_ARTICLE_OR_CLITIC = _set("lo la los las")
# Endings of idiom infinitives ("pensárselo") as (ending, object pronoun, reflexive).
_IDIOM_ENDINGS = (
    ("selos", "los", True), ("selas", "las", True), ("selo", "lo", True), ("sela", "la", True),
    ("los", "los", False), ("las", "las", False), ("lo", "lo", False), ("la", "la", False),
)
_REFLEXIVES = {
    "me": ((1, "Sing"),), "te": ((2, "Sing"),), "se": ((3, "Sing"), (3, "Plur")),
    "nos": ((1, "Plur"),), "os": ((2, "Plur"),),
}
_SUBJECTS = {
    "yo": (1, "Sing"), "tú": (2, "Sing"), "él": (3, "Sing"), "ella": (3, "Sing"), "usted": (3, "Sing"),
    "nosotros": (1, "Plur"), "nosotras": (1, "Plur"), "vosotros": (2, "Plur"), "vosotras": (2, "Plur"),
    "ellos": (3, "Plur"), "ellas": (3, "Plur"), "ustedes": (3, "Plur"), "nadie": (3, "Sing"),
    "alguien": (3, "Sing"),
}
_PREPOSITIONS = _set("a ante bajo con contra de desde en entre hacia hasta para por según sin sobre tras")
_DETERMINERS = _set(
    "el un una unos unas al del mi mis tu tus su sus nuestro nuestra nuestros nuestras vuestro vuestra "
    "vuestros vuestras este esta estos estas ese esa esos esas aquel aquella aquellos aquellas algún "
    "alguna algunos algunas ningún ninguna cada otro otra otros otras muchos muchas mucha pocos pocas "
    "tantos tantas varios varias ambos ambas cualquier"
)
_PLURAL_DETERMINERS = _set(
    "los las unos unas estos estas esos esas aquellos aquellas mis tus sus nuestros nuestras vuestros "
    "vuestras algunos algunas muchos muchas pocos pocas varios varias"
)
_FEMALE = re.compile(
    r"\b(girl|girlfriend|woman|female|daughter|aunt|lady|mother|wife|sister|grandmother|granddaughter|niece|"
    r"queen|bride)\b", re.IGNORECASE)
_DEGREE = _set("muy tan más menos bastante demasiado")
_PREVERBAL = _set("no ya nunca siempre también tampoco casi jamás ni apenas todavía aún solo sólo")


def _closed_class() -> dict[str, tuple[str, str]]:
    table: dict[str, tuple[str, str]] = {}
    by_pos = {
        "PRON": (
            "me te se nos os le les yo tú él ella ello nosotros nosotras vosotros vosotras ellos ellas "
            "usted ustedes mí ti conmigo contigo consigo esto eso aquello éste ésta éstos éstas ése ésa "
            "ésos ésas qué quién quiénes cuál cuáles quien quienes cual algo alguien nadie"
        ),
        "DET": (
            "el mi mis tu tus su sus nuestro nuestra nuestros nuestras vuestro vuestra vuestros vuestras "
            "este esta estos estas ese esa esos esas aquel aquella aquellos aquellas algún ningún cada"
        ),
        "ADP": "a ante con contra de desde en entre hacia hasta por según sin tras al del",
        "CCONJ": "y e o u ni pero sino",
        "SCONJ": "que porque aunque si mientras pues cuando donde",
        "ADV": (
            "no sí muy más menos tan ya también tampoco aquí ahí allí allá acá así cómo dónde cuándo cuánto"
        ),
    }
    for pos, words in by_pos.items():
        for word in words.split():
            table[word] = (word, pos)
    table |= {word: ("un", "DET") for word in ("un", "una", "unos", "unas")}
    return table


_CLOSED = _closed_class()
_FUNCTION_WORDS = frozenset(_CLOSED) | _set(
    "lo la los las un una uno para sobre como mucho muchos mucha muchas todo toda todos todas otro otra"
)

_IR_SER = _set(
    "fui fuiste fue fuimos fuisteis fueron fuera fueras fuéramos fuerais fueran fuese fueses fuésemos "
    "fueseis fuesen"
)
_MOTION_ADVERBS = _set("allí ahí allá aquí acá lejos arriba abajo fuera afuera dentro adentro corriendo")
_SER_COMMANDS = _set(
    "bueno buena tierno tierna honesto honesta amable sincero sincera valiente fuerte paciente realista "
    "discreto discreta sensato sensata tú un una"
)

# Verbs whose command form is rarely used, so a sentence that starts with one is a statement.
_NOT_COMMANDS = _set(
    "ser estar tener querer poder parecer saber haber gustar encantar deber creer necesitar llegar pasar "
    "faltar quedar costar valer doler importar merecer funcionar existir llover"
)
_COMMAND_FOLLOWERS = _set("un una el la los las lo esto eso esta esa ese este aquí ya conmigo a al mi tu")
_GUSTAR = _set("gustar encantar importar apetecer molar chiflar fascinar interesar molestar doler sobrar")
_ATTENTION = _set("mirar oír escuchar esperar perdonar")  # commands when a comma follows
_COMMAND_LEADS = _set("y pero pues venga anda oye ahora tú por favor no entonces bueno vale")

_MODALS = _set("poder querer deber saber soler necesitar intentar lograr conseguir preferir pensar")
_PERIPHRASES = {
    ("ir", "a"), ("tener", "que"), ("haber", "que"), ("acabar", "de"), ("volver", "a"), ("empezar", "a"),
    ("dejar", "de"), ("tratar", "de"), ("llegar", "a"), ("poner", "a"), ("comenzar", "a"), ("ir", "que"),
    ("tener", "de"),
}
_GERUND_AUXILIARIES = _set("estar seguir ir andar venir llevar continuar")

# Verbs that commonly take a reflexive pronoun.
_PRONOMINAL = _set(
    "ir quedar llamar levantar sentar acostar despertar casar marchar callar preocupar acordar olvidar "
    "sentir poner volver quitar meter reír enterar quejar arrepentir atrever apresurar equivocar enamorar "
    "divertir aburrir enfadar enojar calmar tranquilizar mover caer morir encontrar parecer portar fijar "
    "burlar dedicar mudar bañar duchar vestir ocupar rendir alegrar asustar enfermar esconder girar dar "
    "acabar terminar romper perder marear cansar ofender negar convertir sorprender emocionar relajar "
    "peinar lavar detener parar largar pirar cabrear mosquear desmayar escapar acercar alejar apartar "
    "agachar concentrar confundir dormir imaginar comer beber tomar llevar abrir cerrar hundir quemar "
    "cortar separar apuntar acostumbrar empeñar ofender esforzar sincerar rebelar suicidar"
)
# With "se" these are usually impersonal or passive ("se dice", "se venden pisos").
_IMPERSONAL_SE = _set(
    "poder decir ver hablar saber deber tener necesitar vender alquilar buscar permitir prohibir hacer "
    "creer mirar escribir leer oír entender usar esperar explicar pagar servir vivir trabajar comer estar"
)

# Too basic to teach as a unit; "me da igual" is covered by "dar igual".
_BASIC_PHRASES = frozenset((
    "tener que", "hay que", "ir a", "lo siento", "por favor", "de nada", "a ver", "por qué", "a veces",
    "buenos días", "de acuerdo", "me da igual",
))
_NOT_A_GLOSS = re.compile(
    r"^(synonym of|used |expresses|response to|only used|see |misspelling|alternative )", re.IGNORECASE)
# Phrasebook sentences ("estoy embarazada": "I'm pregnant") would hide the words to learn in them.
_PHRASEBOOK = re.compile(r"^(I |I'm |I've |I'd |we |you |do you |are you |can you |could you )|\?$")
_INDEFINITES = _set("algo nada todo alguien uno una eso esto ello lo la")
_PREPOSITION_TAILS = _set("a de en por")
_GAP_WORDS = _set(
    "mucho mucha muchos muchas muchísimo muchísima tanto tanta tantos tantas poco un una unos unas alguna "
    "algún ninguna ningún toda todo la el nada muy más nunca siempre ya también tampoco casi apenas ni "
    "bien realmente totalmente completamente así perfecta"
)

# --- cognates -----------------------------------------------------------------------------------

_SUFFIXES = (
    ("cion", "tion"), ("sion", "sion"), ("idad", "ity"), ("dad", "ty"), ("tad", "ty"), ("amente", "ly"),
    ("emente", "ly"), ("mente", "ly"), ("oso", "ous"), ("osa", "ous"), ("ico", "ic"), ("ica", "ic"),
    ("ico", "ical"), ("ica", "ical"), ("ista", "ist"), ("ismo", "ism"), ("ante", "ant"), ("ente", "ent"),
    ("ivo", "ive"), ("iva", "ive"), ("encia", "ence"), ("ancia", "ance"), ("ario", "ary"), ("orio", "ory"),
    ("izado", "ized"), ("izada", "ized"), ("ado", "ated"), ("ada", "ated"), ("ado", "ed"), ("ada", "ed"),
)
_VERB_SUFFIXES = (
    ("ificar", ("ify",)), ("izar", ("ize",)), ("ar", ("", "e", "ate")), ("er", ("", "e")),
    ("ir", ("", "e")),
)
_UNUSABLE_TAGS = {"obsolete", "archaic", "dated", "rare", "historical"}


def _spelling(word: str) -> str:
    """Spelling with the regular Spanish-English differences removed."""
    word = "".join(c for c in unicodedata.normalize("NFD", word.lower()) if not unicodedata.combining(c))
    for old, new in (("ph", "f"), ("th", "t"), ("rh", "r"), ("chr", "cr"), ("qu", "cu"), ("y", "i"),
                     ("k", "c")):
        word = word.replace(old, new)
    return re.sub(r"(.)\1", r"\1", word)


def _is_cognate(lemma: str, pos: str, senses: list) -> bool:
    """True when an English sense really is the lemma with regular spelling changes."""
    plain = _spelling(lemma)
    spanish = {plain}
    bare = lemma.lower().translate(_UNACCENT)
    if pos == "VERB":
        for suffix, replacements in _VERB_SUFFIXES:
            if bare.endswith(suffix):
                spanish |= {_spelling(bare[: -len(suffix)] + new) for new in replacements}
                break
    else:
        spanish |= {_spelling(bare[: -len(old)] + new) for old, new in _SUFFIXES if bare.endswith(old)}
    if plain.startswith("es") and plain[2:3] not in "aeiou":
        spanish |= {word[1:] for word in spanish if word.startswith("es")}  # "especial", "special"

    def trimmed(words: set[str], endings: str) -> set[str]:
        return words | {w[:-1] for w in words if len(w) > 4 and w[-1] in endings}

    # Verb endings were handled above; trimming more would match "parar" with "par".
    spanish = trimmed(spanish, "" if pos == "VERB" else "aoe")
    usable = [s for s in senses if not _UNUSABLE_TAGS & set(s.tags)]
    for sense in usable[:3]:
        gloss = re.sub(r"\([^()]*\)", " ", sense.gloss)
        for alternative in re.split(r"[;,:/]| or ", gloss):
            words = [w for w in alternative.split() if w.lower() not in ("to", "a", "an", "the")]
            if len(words) == 1 and len(words[0]) > 2 and spanish & trimmed({_spelling(words[0])}, "es"):
                return True
    return False


# --- internal records -----------------------------------------------------------------------------


@dataclass(eq=False)
class _Tok:
    cue: int  # index into the cue list
    i: int
    text: str
    start: int
    end: int
    word: bool
    lower: str
    initial: bool = False
    lemma: str = ""
    pos: str = "PUNCT"
    morph: Morph = field(default_factory=Morph)
    irregular: bool = False
    clitics: tuple[str, ...] = ()  # pronouns attached to the verb
    agreeing: str | None = None  # reflexive pronoun that agrees with the verb
    reflexive: bool = False  # the verb is pronominal here
    name: bool = False
    entries: list = field(default_factory=list)
    spacy_pos: str = ""
    spacy_lemma: str = ""
    spacy_morph: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Phrase:
    canonical: str
    words: tuple[str, ...]
    head: str
    verbal: bool
    reflexive: bool
    hand: bool
    pronoun: str = ""  # object pronoun the idiom carries: "lo" in "pasarlo bien"


class _Context:
    """What surrounds one word of a sentence. Words before it are already analyzed."""

    def __init__(self, sent: list[_Tok], k: int):
        self.sent, self.k, self.tok = sent, k, sent[k]
        self.prev = sent[k - 1] if k and sent[k - 1].word else None
        self.prev2 = sent[k - 2] if self.prev and k > 1 and sent[k - 2].word else None
        self.next = sent[k + 1] if k + 1 < len(sent) and sent[k + 1].word else None
        start = k
        while start and sent[start - 1].word:
            start -= 1
        self.clause = sent[start:k]  # words since the last punctuation

    def prev_in(self, words) -> bool:
        return self.prev is not None and self.prev.lower in words

    def next_in(self, words) -> bool:
        return self.next is not None and self.next.lower in words

    def next_can_be(self, *pos: str) -> bool:
        return self.next is not None and any(e.pos in pos for e in self.next.entries)

    def prev_verb(self, *lemmas: str) -> bool:
        return self.prev is not None and self.prev.pos == "VERB" and self.prev.lemma in lemmas

    @property
    def after_determiner(self) -> bool:
        return self.prev is not None and (
            self.prev.lower in _DETERMINERS
            or self.prev.lower in _ARTICLE_OR_CLITIC and self.prev.pos == "DET"
        )

    @property
    def after_clitic(self) -> bool:
        return self.prev_in(_ONLY_CLITICS) or self.prev_in(_ARTICLE_OR_CLITIC) and self.prev.pos == "PRON"

    @property
    def infinitive_expected(self) -> bool:
        if self.prev_verb(*_MODALS):
            return True
        return (self.prev_in(("a", "que", "de")) and self.prev2 is not None and self.prev2.pos == "VERB"
                and (self.prev2.lemma, self.prev.lower) in _PERIPHRASES)

    @property
    def past_time(self) -> bool:
        words = [t.lower for t in self.sent]
        return any(w in ("ayer", "anoche", "anteayer") and (not i or words[i - 1] not in ("de", "desde"))
                   for i, w in enumerate(words))

    @property
    def negated(self) -> bool:
        return any(t.lower == "no" for t in self.clause)

    @property
    def subjunctive_trigger(self) -> bool:
        return any(t.lower in ("que", "quizás", "quizá", "ojalá", "aunque", "cuando") for t in self.clause)

    def _marked(self, opening: str, closing: str) -> bool:
        before = [t.text for t in self.sent[: self.k]]
        if opening in before and closing not in before[len(before) - before[::-1].index(opening):]:
            return True
        return self.sent[-1].text == closing or any(t.text == closing for t in self.sent[self.k:])

    @property
    def exclamation(self) -> bool:
        return self._marked("¡", "!")

    @property
    def question(self) -> bool:
        return self._marked("¿", "?")

    @property
    def vocative_follows(self) -> bool:
        rest = self.sent[self.k + 1: self.k + 3]
        if rest and rest[0].text == ",":
            rest = rest[1:]
        return bool(rest) and rest[0].word and (rest[0].name or rest[0].lower in ("tío", "tía", "hombre"))


_NLP = None
_NLP_LOCK = threading.Lock()


def _spacy():
    global _NLP
    with _NLP_LOCK:
        if _NLP is None:
            import spacy

            _NLP = spacy.load(SPACY_MODEL, exclude=["parser", "ner"])
        return _NLP


# --- tokens and sentences -------------------------------------------------------------------------


def _tokenize(cue_index: int, text: str) -> list[_Tok]:
    out = []
    for i, match in enumerate(_TOKEN.finditer(text)):
        surface = match.group()
        out.append(_Tok(cue=cue_index, i=i, text=surface, start=match.start(), end=match.end(),
                        word=any(c.isalnum() for c in surface),
                        lower=unicodedata.normalize("NFC", surface).lower().replace("’", "'")))
    return out


def _sentences(cues: list[Cue], per_cue: list[list[_Tok]]) -> list[list[_Tok]]:
    """Sentences across cues: an unfinished cue continues into the next one after a short pause."""
    sentences: list[list[_Tok]] = []
    current: list[_Tok] = []

    def flush() -> None:
        if current:
            first = next((t for t in current if t.word), None)
            if first:
                first.initial = True
            sentences.append(list(current))
            current.clear()

    previous: Cue | None = None
    for cue, tokens in zip(cues, per_cue):
        if not tokens:
            continue
        if previous is None or cue.start_ms - previous.end_ms >= MERGE_GAP_MS \
                or len(current) >= MAX_SENTENCE_TOKENS:
            flush()
        previous = cue
        for n, tok in enumerate(tokens):
            new_line = not cue.text[: tok.start].rsplit("\n", 1)[-1].strip()
            if new_line and tok.text in _DASHES:
                flush()  # another speaker
            current.append(tok)
            last = current[-2] if len(current) > 1 else None
            ender = tok.text in _ENDERS or (tok.text in _CLOSERS and last and last.text in _ENDERS
                                            and last.end == tok.start)
            if not ender or (tok.text == "." and last and last.lower in _ABBREVIATIONS):
                continue
            following = tokens[n + 1] if n + 1 < len(tokens) else None
            if following and following.start == tok.end and (following.text in _ENDERS | _CLOSERS):
                continue
            flush()
    flush()
    return sentences


class Analyzer:
    def __init__(self, lexicon):
        self.lexicon = lexicon
        self._phrase_index: dict[str, list[_Phrase]] | None = None
        self._frequent: float | None = None

    # --- public ----------------------------------------------------------------------------------

    def analyze(self, cues: list[Cue]) -> tuple[list[BundleCue], list[Unit]]:
        per_cue = [_tokenize(c, cue.text) for c, cue in enumerate(cues)]
        sentences = _sentences(cues, per_cue)
        self._tag(sentences)
        for sent in sentences:
            for tok in sent:
                if tok.word:
                    tok.entries = self._lookup(tok.lower)
                else:
                    tok.lemma, tok.pos = tok.text, "PUNCT"
        self._mark_names(sentences)
        units: list[Unit] = []
        for sent in sentences:
            for k, tok in enumerate(sent):
                if tok.word:
                    self._resolve(_Context(sent, k))
            self._mark_reflexives(sent)
            units.extend(self._units(cues, sent))

        order = {cue.id: c for c, cue in enumerate(cues)}
        units.sort(key=lambda u: (order[u.cue_id], u.token_start))
        recurrence = Counter(unit.key for unit in units)
        for unit in units:
            unit.recurrence = recurrence[unit.key]
        bundle_cues = [
            BundleCue(id=cue.id, start_ms=cue.start_ms, end_ms=cue.end_ms, es=cue.text, tokens=[
                Token(i=t.i, text=t.text, start=t.start, end=t.end, lemma=t.lemma, pos=t.pos, is_word=t.word)
                for t in tokens
            ])
            for cue, tokens in zip(cues, per_cue)
        ]
        return bundle_cues, units

    # --- lookup and tagging ------------------------------------------------------------------------

    def _lookup(self, lower: str) -> list:
        entries = self.lexicon.forms(lower)
        if not entries and lower != lower.translate(_UNACCENT):
            entries = self.lexicon.forms(lower.translate(_UNACCENT))  # "vé", "dió"
        return entries

    def _tag(self, sentences: list[list[_Tok]]) -> None:
        if not sentences:
            return
        from spacy.tokens import Doc

        nlp = _spacy()
        docs = (Doc(nlp.vocab, words=[t.text for t in sent]) for sent in sentences)
        for sent, doc in zip(sentences, nlp.pipe(docs, batch_size=64)):
            for tok, tagged in zip(sent, doc):
                tok.spacy_pos, tok.spacy_lemma = tagged.pos_, tagged.lemma_
                tok.spacy_morph = tagged.morph.to_dict()

    def _mark_names(self, sentences: list[list[_Tok]]) -> None:
        """Proper nouns: capitalised words that are not ordinary words used at the start of a sentence."""
        words = [(sent, k, t) for sent in sentences for k, t in enumerate(sent) if t.word]
        lowercase = {t.lower for _, _, t in words if t.text[:1].islower()}
        capitalised: dict[str, list] = {}
        for sent, k, tok in words:
            if tok.text[:1].isupper() and not (len(tok.text) > 1 and tok.text.isupper()):
                capitalised.setdefault(tok.lower, []).append((sent, k, tok))
        skip = (lowercase | _TITLES | _ABBREVIATIONS | _INTERJECTIONS | _NUMBERS | _FUNCTION_WORDS
                | _ALONE_INTERJECTIONS)
        for lower, found in capitalised.items():
            if lower in skip:
                continue
            sent, k, first = found[0]
            entries = first.entries
            mid = sum(not tok.initial for _, _, tok in found)
            common = max((self.lexicon.lemma_zipf(e.lemma, e.pos) for e in entries if e.pos != "PROPN"),
                         default=0.0)
            proper = any(e.pos == "PROPN" for e in entries)
            if not entries:
                is_name = not _elongated(lower) and self._split(_Context(sent, k), []) is None and (
                    mid > 0 or len(found) > 1 or first.spacy_pos == "PROPN")
            elif all(e.pos == "PROPN" for e in entries):
                is_name = True
            else:
                verb = any(e.pos == "VERB" for e in entries)
                is_name = mid > 0 and (common < 3.0 or proper and common < 5.0
                                       or mid > 1 and common < 5.0 and not verb)
            if is_name:
                for _, _, tok in found:
                    tok.name = True

    # --- one word ----------------------------------------------------------------------------------

    def _resolve(self, ctx: _Context) -> None:
        tok = ctx.tok
        lower = tok.lower
        if tok.name:
            tok.lemma, tok.pos = tok.text, "PROPN"
        elif any(c.isdigit() for c in lower) or lower in _NUMBERS:
            tok.lemma, tok.pos = lower, "NUM"
        elif self._is_interjection(ctx):
            tok.lemma, tok.pos = lower, "INTJ"
        elif lower in _ARTICLE_OR_CLITIC:
            tok.lemma, tok.pos = lower, self._article_or_clitic(ctx)
        elif lower in _CLOSED:
            tok.lemma, tok.pos = _CLOSED[lower]
        else:
            self._resolve_open(ctx)

    def _is_interjection(self, ctx: _Context) -> bool:
        lower = ctx.tok.lower
        if lower in _INTERJECTIONS or _elongated(lower) and not ctx.tok.entries:
            return True
        if lower == "gracias":
            return not ctx.after_determiner
        return lower in _ALONE_INTERJECTIONS and ctx.prev is None and ctx.next is None and lower != "vamos"

    def _resolve_open(self, ctx: _Context) -> None:
        tok = ctx.tok
        candidates = _candidates(tok.entries)
        chosen = self._homograph(ctx)
        if chosen is None:
            split = self._split(ctx, [e for e in tok.entries if e.pos != "PROPN"])
            if split:
                entry, tok.morph, tok.clitics = split
                tok.lemma, tok.pos, tok.irregular = entry.lemma, "VERB", entry.irregular
                return
            if not candidates:
                self._unknown(tok)
                return
            keys = list(candidates)
            chosen = max(keys, key=lambda key: self._score(key, candidates[key], keys.index(key), ctx))
        tok.lemma, tok.pos = self._refine_nominal(chosen, candidates, ctx)
        entries = candidates.get((tok.lemma, tok.pos), [])
        if tok.pos == "VERB" and entries:
            entry = self._pick_form(entries, ctx)
            tok.morph, tok.irregular = entry.morph.model_copy(), entry.irregular
        elif tok.pos in ("NOUN", "ADJ"):
            plural = any(e.morph.number == "Plur" for e in entries)
            if tok.lower == tok.lemma:  # "el martes" but "los martes"
                plural = plural and ctx.prev_in(_PLURAL_DETERMINERS)
            tok.morph = Morph(number="Plur" if plural else "Sing")

    def _refine_nominal(self, chosen: tuple[str, str], candidates: dict, ctx: _Context) -> tuple[str, str]:
        lemma, pos = chosen
        if pos != "NOUN":
            return chosen
        counted = ctx.after_determiner or ctx.prev is not None and ctx.prev.pos in ("NUM", "ADJ")
        if (lemma, "ADJ") in candidates and not counted:
            return lemma, "ADJ"  # "como loco", but "un loco"
        surface = ctx.tok.lower
        if surface != lemma and (surface, "NOUN") in candidates:
            senses = self.lexicon.senses(surface, "NOUN")
            if senses and _FEMALE.search(senses[0].gloss):
                return surface, "NOUN"  # "tía" and "hija" are words of their own, not "tío" and "hijo"
        return chosen

    def _unknown(self, tok: _Tok) -> None:
        """A word the lexicon does not have: take spaCy's word for it."""
        pos = tok.spacy_pos
        if pos in ("", "PUNCT", "SYM", "X", "SPACE") or tok.lower in _ABBREVIATIONS or (
                pos == "PROPN" and not tok.text[:1].isupper()):
            pos = "NOUN"
        if pos == "AUX":
            pos = "VERB"
        lemma = tok.spacy_lemma.lower().split()
        tok.lemma = tok.text if pos == "PROPN" else lemma[0] if lemma else tok.lower
        tok.pos = pos
        morph = tok.spacy_morph
        person = morph.get("Person")
        tok.morph = Morph(
            verb_form=morph.get("VerbForm") if pos == "VERB" else None,
            mood=morph.get("Mood") if pos == "VERB" else None,
            tense=morph.get("Tense") if pos == "VERB" else None,
            person=int(person) if pos == "VERB" and person in ("1", "2", "3") else None,
            number=morph.get("Number"),
        )

    def _article_or_clitic(self, ctx: _Context) -> str:
        """"la casa" has an article, "la quiero" a pronoun."""
        following = ctx.next
        if following is None:
            return "PRON"
        verbs = [e for e in following.entries if e.pos == "VERB" and e.morph.verb_form == "Fin"]
        if not verbs:
            return "DET"
        nominal = any(e.pos in ("NOUN", "ADJ", "NUM") for e in following.entries)
        if not nominal or following.lower in ("sé", "he", "ha", "has", "hay", "siento", "veo", "tengo"):
            return "PRON"
        if ctx.prev_in(_PREVERBAL | _ONLY_CLITICS | frozenset(_SUBJECTS)) or ctx.prev and ctx.prev.name:
            return "PRON"
        adjective = any(e.pos == "ADJ" for e in following.entries)
        return "PRON" if ctx.tok.lower == "lo" and not adjective else "DET"

    def _homograph(self, ctx: _Context) -> tuple[str, str] | None:
        """Rules for frequent words with several readings. None leaves the choice to scoring."""
        word, prev, following = ctx.tok.lower, ctx.prev, ctx.next
        det, start = ctx.after_determiner, ctx.prev is None
        alone = start and following is None
        nominal = det or ctx.prev_in(_PREPOSITIONS)
        object_before = ctx.after_clitic or ctx.prev_in(("no", "yo", "ya", "nunca"))
        if word == "sé":
            command = start and following is not None and (
                following.lower in _SER_COMMANDS
                or all(e.pos == "ADJ" for e in following.entries) and bool(following.entries))
            return ("ser" if command else "saber"), "VERB"
        if word in _IR_SER:
            if word.startswith("fuera") and (ctx.prev_in(("de", "por", "ahí", "aquí", "hacia")) or alone):
                return "fuera", "ADV"
            motion = (ctx.prev_in(("me", "te", "se", "nos", "os")) or ctx.next_in(("a", "al"))
                      or ctx.next_in(_MOTION_ADVERBS))
            return ("ir" if motion else "ser"), "VERB"
        if word == "vino":
            drink = nominal or ctx.prev_in(("mucho", "poco", "tanto", "demasiado")) \
                or ctx.prev_verb("beber", "tomar", "pedir", "servir")
            return ("vino", "NOUN") if drink else ("venir", "VERB")
        if word == "como":
            eats = ctx.after_clitic or ctx.prev_in(("yo",)) or ctx.tok.spacy_pos == "VERB" or (
                ctx.prev_in(("no", "ya", "nunca", "siempre"))
                and not ctx.next_in(("tú", "yo", "él", "ella", "usted", "antes", "quieras", "si", "que")))
            # "Como pizza los viernes": a bare noun follows and nothing else could be the verb
            eats = eats or start and following is not None and bool(following.entries) \
                and all(e.pos == "NOUN" for e in following.entries) and not any(
                    e.pos == "VERB" and e.morph.verb_form == "Fin"
                    for t in ctx.sent[ctx.k + 1:] for e in t.entries)
            if eats:
                return "comer", "VERB"
            return "como", "SCONJ" if ctx.next_can_be("VERB") else "ADP"
        if word == "para":
            stops = (
                ctx.prev_in(("se", "no", "nunca"))
                and not ctx.next_in(_DETERMINERS | _CLITICS | frozenset(_SUBJECTS) | {"mí", "ti", "eso"})
            ) or (start and (following is None and ctx.exclamation or ctx.next_in(("ya",))))
            return ("parar", "VERB") if stops else ("para", "ADP")
        if word == "sobre":
            return ("sobre", "NOUN") if det else ("sobre", "ADP")
        if word in ("casa", "casas"):
            return ("casar", "VERB") if ctx.prev_in(("se", "te")) and not det else ("casa", "NOUN")
        if word == "nada":
            swims = ctx.prev_in(("se", "él", "ella")) or prev is not None and prev.pos in ("NOUN", "PROPN") \
                and ctx.next_in(("muy", "bien", "mal", "mucho", "como", "en", "todos", "rápido"))
            return ("nadar", "VERB") if swims else ("nada", "PRON")
        if word in ("era", "eras"):
            return ("era", "NOUN") if det else ("ser", "VERB")
        if word == "sólo":
            return "solo", "ADV"
        if word == "solo":
            adjective = det or ctx.prev_verb("estar", "quedar", "vivir", "sentir", "dejar", "seguir", "ir")
            return "solo", "ADJ" if adjective else "ADV"
        if word in ("traje", "trajes"):
            return ("traje", "NOUN") if det else ("traer", "VERB")
        if word in ("cuenta", "cuentas"):
            if det or ctx.prev_in(("en", "por")) or ctx.prev_verb("dar"):
                return "cuenta", "NOUN"
            verb = object_before or ctx.prev_in(_SUBJECTS) or ctx.prev_in(("que", "quién")) \
                or ctx.next_in(("conmigo",)) or start
            return ("contar", "VERB") if verb else ("cuenta", "NOUN")
        if word == "bajo":
            if object_before:
                return "bajar", "VERB"
            if not det and ctx.next_in(_DETERMINERS | _ARTICLE_OR_CLITIC):
                return "bajo", "ADP"  # "está bajo la cama"
            if ctx.prev_verb("ser", "estar") or prev is not None and prev.pos == "NOUN":
                return "bajo", "ADJ"
            return ("bajo", "NOUN") if det else ("bajo", "ADP")
        if word == "cara":
            dear = ctx.prev_in(_DEGREE) or ctx.prev_verb("ser", "estar", "parecer", "salir")
            return ("caro", "ADJ") if dear else ("cara", "NOUN")
        if word == "mira":
            return ("mira", "NOUN") if det else ("mirar", "VERB")
        if word == "vale":
            worth = ctx.prev_in(("no", "más", "menos", "cuánto", "que", "me", "te", "se", "eso", "esto")) \
                or ctx.next_in(("la", "mucho", "nada", "para", "más", "como", "de"))
            return ("valer", "VERB") if worth or not (start or following is None) else ("vale", "INTJ")
        if word == "venga":
            if start and (following is None or ctx.next_in(("ya", "va", "hombre", "tío", "vamos"))):
                return "venga", "INTJ"
            return "venir", "VERB"
        if word == "anda":
            if start and (following is None or ctx.next_in(("ya", "hombre"))):
                return "anda", "INTJ"
            return "andar", "VERB"
        if word in ("oye", "oiga"):
            return ("oye", "INTJ") if start and following is None and word == "oye" else ("oír", "VERB")
        if word == "vaya":
            exclaims = start and (following is None or ctx.next_in(("un", "una", "tela"))
                                  or ctx.exclamation and ctx.next_can_be("NOUN"))
            return ("vaya", "INTJ") if exclaims else ("ir", "VERB")
        if word in ("ve", "ves"):
            seeing = word == "ves" or ctx.after_clitic or ctx.prev_in(_SUBJECTS) or ctx.prev_in(("no", "que"))
            going = not seeing and start and (following is None or ctx.next_in(("a", "al", "con")))
            return ("ir" if going else "ver"), "VERB"
        if word == "ven":
            comes = start and not ctx.negated and (
                following is None or ctx.next_in(("aquí", "acá", "conmigo", "a", "ya", "con")))
            return ("venir" if comes else "ver"), "VERB"
        if word == "di":
            gave = ctx.after_clitic or ctx.prev_in(("yo", "ya", "no"))
            return ("dar" if gave else "decir"), "VERB"
        if word in ("sal", "haz"):
            if det:
                return word, "NOUN"
            return ("salir" if word == "sal" else "hacer"), "VERB"
        if word in ("suelo", "paso", "sobra", "trabajo", "cambio", "ayuda", "espera", "sueño", "juego"):
            if det:
                return word, "NOUN"
            return None
        if word in ("he", "ha", "has", "han", "hemos", "habéis", "hay"):
            return "haber", "VERB"
        if word in ("siento", "sientes"):
            return "sentir", "VERB"
        if word == "hecho":
            if ctx.prev_verb("haber") or alone:
                return "hacer", "VERB"
            return ("hecho", "NOUN") if det or ctx.prev_in(("de",)) else None
        if word in ("perdona", "perdone"):
            return "perdonar", "VERB"
        if word in ("bueno", "claro") and start and following is None:
            return word, "INTJ"
        if word in ("peor", "peores", "mayor", "mayores", "menor", "menores"):
            return word.removesuffix("es"), "ADJ"  # not "malo", "grande" or "pequeño"
        return None

    def _score(self, key: tuple[str, str], entries: list, rank: int, ctx: _Context) -> float:
        lemma, pos = key
        zipf = self.lexicon.lemma_zipf(lemma, pos)
        score = 0.6 * zipf - 0.05 * rank
        if zipf < 1.5:
            score -= 2
        if all(e.rare for e in entries):
            score -= 2
        spacy_pos = {"AUX": "VERB", "PROPN": "NOUN", "CCONJ": "SCONJ"}.get(ctx.tok.spacy_pos,
                                                                           ctx.tok.spacy_pos)
        if spacy_pos == ("SCONJ" if pos == "CCONJ" else pos):
            score += 2 if zipf >= 3.5 else 1  # its tag must not lift a rare noun over a common verb
        return score + self._context_score(pos, {e.morph.verb_form for e in entries}, ctx)

    def _context_score(self, pos: str, verb_forms: set, ctx: _Context) -> float:
        prev = ctx.prev
        det, clitic = ctx.after_determiner, ctx.after_clitic
        subject, preposition = ctx.prev_in(_SUBJECTS), ctx.prev_in(_PREPOSITIONS)
        haber, copula = ctx.prev_verb("haber"), ctx.prev_verb("ser", "estar", "parecer", "quedar")
        degree = ctx.prev_in(_DEGREE) or ctx.prev_in(("qué",)) and not any(
            e.pos == "VERB" and e.morph.verb_form == "Fin" for e in ctx.tok.entries)
        after_noun = prev is not None and prev.pos == "NOUN"
        score = 0.0
        if pos == "VERB":
            score += 4 * clitic + 3 * subject + 2 * ctx.prev_in(_PREVERBAL) - 2 * degree
            if det and "Inf" not in verb_forms:
                score -= 4
            if preposition:
                score += 2 if "Inf" in verb_forms else -3
            if haber:
                score += 5 if "Part" in verb_forms else -3
            if ctx.infinitive_expected and "Inf" in verb_forms:
                score += 4
            if "Ger" in verb_forms and ctx.prev_verb(*_GERUND_AUXILIARIES):
                score += 4
            finite_before = prev is not None and prev.pos == "VERB" and prev.morph.verb_form == "Fin"
            if (copula or finite_before) and verb_forms == {"Fin"}:
                score -= 2
            if prev is None and "Fin" in verb_forms:
                if ctx.vocative_follows:
                    score += 3  # "Escucha, Marta" is no noun
                elif ctx.next_in(_DETERMINERS | _ARTICLE_OR_CLITIC | {"a"}):
                    score += 1
        elif pos == "NOUN":
            score += 4 * det + 2 * preposition - 4 * clitic - 2 * subject - 2 * haber
            score -= ctx.prev_in(("no",))
            if prev is not None and (prev.pos == "NUM" or prev.pos == "ADJ"):
                score += 3 if prev.pos == "NUM" else 1.5
        elif pos == "ADJ":
            score += det + 3 * copula + 3 * degree + 2 * after_noun - 2 * haber - 3 * clitic
        elif pos == "INTJ":
            score += 2 if prev is None and ctx.next is None else -3
        elif pos == "ADV":
            score += 0.5 * (prev is not None and prev.pos == "VERB") + degree - 3 * clitic
        elif pos == "ADP":
            score += 1.5 * ctx.next_can_be("DET", "NOUN", "PRON", "NUM", "PROPN") - 3 * clitic
        elif pos == "PRON":
            score += 1.5 * ctx.next_can_be("VERB")
        elif pos == "DET":
            score += 2 if ctx.next_can_be("NOUN", "ADJ", "NUM") else -2
        elif pos in ("PHRASE", "PROPN"):
            score -= 5
        return score

    def _pick_form(self, entries: list, ctx: _Context):
        forms = [e for e in entries if e.morph.verb_form] or entries
        return max(forms, key=lambda e: self._form_score(e, ctx))

    def _form_score(self, entry, ctx: _Context) -> float:
        morph = entry.morph
        score = -1.0 if entry.rare else 0.0
        if morph.verb_form == "Part":
            return score + (6 if ctx.prev_verb("haber") else 1 if ctx.prev_verb("ser", "estar") else 0)
        if morph.verb_form == "Inf":
            return score + (6 if ctx.infinitive_expected else 0.5)
        if morph.verb_form != "Fin":
            return score + (1 if morph.verb_form == "Ger" else -5)
        score += {"Ind": 1.0, "Cnd": 0.8, "Sub": 0.2}.get(morph.mood, 0.0)
        score += {"Pres": 0.3, "Past": 0.2, "Imp": 0.1}.get(morph.tense, 0.0)
        score += {3: 0.3, 1: 0.2, 2: 0.1}.get(morph.person, 0.0) + 0.05 * (morph.number == "Sing")
        if ctx.prev_verb("haber") or ctx.infinitive_expected:
            score -= 5
        slot = (morph.person, morph.number)
        for tok in reversed(ctx.clause[-3:]):
            if tok.lower in _SUBJECTS:
                score += 3 * (_SUBJECTS[tok.lower] == slot)
                break
        for tok in reversed(ctx.clause):
            if tok.lower not in _CLITICS:
                break
            if entry.lemma in _GUSTAR:
                score += 2 * (morph.person == 3)  # "me encantaría": the pronoun is not the subject
            elif slot in _REFLEXIVES.get(tok.lower, ()):
                score += {"me": 0.6, "te": 1.0}.get(tok.lower, 2.0)
        if morph.tense == "Past" and ctx.past_time:
            score += 1  # "anoche salimos", not "we go out"
        blocked = ctx.subjunctive_trigger or ctx.negated
        leading = all(t.lower in _COMMAND_LEADS for t in ctx.clause)
        if morph.mood == "Sub":
            score += 2 * blocked - 3 * (morph.tense == "Fut")
        elif morph.mood == "Imp":
            if blocked or ctx.question:
                score -= 3
            elif slot == (2, "Sing"):
                score += 3 if leading and self._commands(entry.lemma, ctx) else -1
            elif morph.person == 3:
                score += 2 if leading else -2
        return score

    def _commands(self, lemma: str, ctx: _Context) -> bool:
        """A sentence-initial "habla" can be "he speaks" or "speak": is it a command?"""
        if lemma in _NOT_COMMANDS:
            return False
        if ctx.vocative_follows or ctx.exclamation:
            return True
        if ctx.next is None:
            return lemma in _ATTENTION or sum(t.word for t in ctx.sent) == 1
        return ctx.next.lower in _COMMAND_FOLLOWERS

    # --- attached pronouns ---------------------------------------------------------------------------

    def _split(self, ctx: _Context, whole: list):
        """(verb entry, morph, clitics) when the word reads as a verb with attached pronouns.

        `whole` holds the lexicon's readings of the word as it stands; they compete with the split.
        """
        word = ctx.tok.lower
        accented = word != word.translate(_UNACCENT)
        for splits in _enclitic_splits(word):  # two pronouns before one
            best = None
            for stem, clitics in splits:
                for variant, restored in _stem_variants(stem, clitics):
                    for entry in self.lexicon.forms(variant):
                        if entry.pos != "VERB" or not _takes(entry, clitics, restored):
                            continue
                        if whole and not _accent_fits(accented, entry, variant, clitics):
                            continue
                        rank = (self.lexicon.lemma_zipf(entry.lemma, "VERB"), entry.morph.mood == "Imp")
                        if best is None or rank > best[0]:
                            best = rank, entry, clitics
            if best is None:
                continue
            (zipf, _), entry, clitics = best
            same = [e for e in whole if e.pos == "VERB" and e.lemma == entry.lemma]
            if whole and not same and not self._beats(zipf, whole, accented, ctx):
                continue
            noun = any(e.pos in ("NOUN", "ADJ") for e in whole)
            opening = ctx.prev is None or ctx.prev.lower in _COMMAND_LEADS
            if noun and not accented and entry.morph.verb_form == "Fin" and not opening:
                continue  # "tienes correos": a noun in mid-sentence is no command
            commands = [e for e in same if e.morph.mood == "Imp"]
            if entry.morph.verb_form == "Inf" and commands and ctx.prev is None:
                entry = commands[0]  # "iros", "sentaros"
            if entry.morph.verb_form in ("Inf", "Ger"):
                morph = Morph(verb_form=entry.morph.verb_form)
            else:
                morph = Morph(verb_form="Fin", mood="Imp", person=entry.morph.person,
                              number=entry.morph.number)
            return entry, morph, clitics
        return None

    def _beats(self, zipf: float, whole: list, accented: bool, ctx: _Context) -> bool:
        """Whether a split reading outweighs what the word means as it stands."""
        other = max(self.lexicon.lemma_zipf(e.lemma, e.pos) for e in whole)
        kinds = {e.pos for e in whole}
        if kinds == {"INTJ"}:
            return zipf >= 4.0
        if kinds == {"VERB"}:
            return zipf > other + 1.0  # "vete": ir, not vetar
        return zipf > other + (0.0 if accented else 1.5)

    # --- pronominal verbs ------------------------------------------------------------------------------

    def _mark_reflexives(self, sent: list[_Tok]) -> None:
        verbs = [(k, self._chain_start(sent, k)) for k, tok in enumerate(sent) if tok.pos == "VERB"]
        auxiliaries = {i for k, j in verbs for i in range(j, k)}
        for k, j in verbs:
            tok = sent[k]
            # in "se va a poner" the "se" belongs to "poner", not to "va"
            if tok.lemma == "haber" or k in auxiliaries and not tok.clitics:
                continue
            clitics = self._clitics_of(sent, k)
            pronoun = next((c for c in clitics if c in _REFLEXIVES), None)
            if pronoun is None:
                continue
            if pronoun == "se" and _ARTICLE_OR_CLITIC & set(clitics):
                continue  # "se lo dije": that "se" means "to him"
            governor = sent[j].morph
            if governor.verb_form == "Fin":
                if (governor.person, governor.number) not in _REFLEXIVES[pronoun] and not (
                        pronoun == "se" and governor.person == 3):
                    continue
            elif pronoun != "se" and tok.lemma not in _PRONOMINAL:
                continue  # "quiero verte" agrees with nothing
            tok.agreeing = pronoun
            tok.reflexive = pronoun != "se" or (
                tok.lemma not in _IMPERSONAL_SE
                and (tok.lemma in _PRONOMINAL or self._has_reflexive_sense(tok.lemma))
            )

    def _clitics_of(self, sent: list[_Tok], k: int) -> list[str]:
        """Pronouns of the verb at `k`: those before its verb chain, then those attached to it."""
        before = []
        i = self._chain_start(sent, k) - 1
        while i >= 0 and sent[i].word and sent[i].lower in _CLITICS:
            before.insert(0, sent[i].lower)
            i -= 1
        return before + list(sent[k].clitics)

    def _chain_start(self, sent: list[_Tok], k: int) -> int:
        """Index of the auxiliary that carries the pronouns of the verb at `k` ("me voy a ir")."""
        j = k
        while j and sent[j - 1].word:
            previous, form = sent[j - 1], sent[j].morph.verb_form
            verb = previous.lemma if previous.pos == "VERB" else ""
            carried = (form == "Part" and verb == "haber" or form == "Ger" and verb in _GERUND_AUXILIARIES
                       or form == "Inf" and verb in _MODALS)
            if carried:
                j -= 1
            elif (form == "Inf" and previous.lower in ("a", "que", "de") and j > 1
                  and sent[j - 2].pos == "VERB" and (sent[j - 2].lemma, previous.lower) in _PERIPHRASES):
                j -= 2
            else:
                break
        return j

    def _has_reflexive_sense(self, lemma: str) -> bool:
        return any({"reflexive", "pronominal"} & set(s.tags) and not {"El-Salvador", "Mexico"} & set(s.tags)
                   for s in self.lexicon.senses(lemma, "VERB"))

    # --- phrases ---------------------------------------------------------------------------------------

    def _phrases(self) -> dict[str, list[_Phrase]]:
        if self._phrase_index is not None:
            return self._phrase_index
        hand = set()
        if _HAND_PHRASES.is_file():
            hand = {line.split("\t")[0].strip().lower()
                    for line in _HAND_PHRASES.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")}
        index: dict[str, list[_Phrase]] = {}
        for canonical, gloss in self.lexicon.phrases().items():
            words = tuple(canonical.lower().split())
            if len(words) < 2 or canonical in _BASIC_PHRASES or _NOT_A_GLOSS.match(gloss):
                continue
            listed = canonical in hand
            if not listed and (
                _PHRASEBOOK.search(gloss)
                or words[0] == "no" and words[1] in _CLITICS  # "no te preocupes"
                or self._is_short_sentence(words)  # "me llamo", "te quiero"
                or all(w in _FUNCTION_WORDS or self.lexicon.zipf(w) >= 5.4 for w in words)  # "en casa"
                or all(w in _INDEFINITES for w in words[1:])  # "dar algo"
            ):
                continue
            first, pronoun = words[0], ""
            base = first[:-2] if len(first) > 3 and first.endswith("se") else first
            reflexive = base != first
            for ending, carried, pronominal in _IDIOM_ENDINGS:
                stem = first.removesuffix(ending).translate(_UNACCENT)
                if first.endswith(ending) and self._is_infinitive(stem):
                    base, pronoun, reflexive = stem, carried, pronominal
                    break
            verbal = self._is_infinitive(base)
            head = base if verbal else first
            index.setdefault(head, []).append(
                _Phrase(canonical, words, head, verbal, verbal and reflexive, listed, pronoun))
        self._phrase_index = index
        return index

    def _is_short_sentence(self, words: tuple[str, ...]) -> bool:
        """A pronoun and a conjugated verb is a phrasebook line, not a lexical unit."""
        return len(words) == 2 and words[0] in _CLITICS and any(
            e.pos == "VERB" and e.morph.verb_form == "Fin" for e in self.lexicon.forms(words[1]))

    def _is_infinitive(self, word: str) -> bool:
        return word.endswith(("ar", "er", "ir", "ír")) and any(
            e.pos == "VERB" and e.lemma == word and e.morph.verb_form == "Inf"
            for e in self.lexicon.forms(word))

    def _match_phrases(self, sent: list[_Tok]) -> list[tuple[int, int, _Phrase, list[int]]]:
        """Non-overlapping phrase matches as (start, end, phrase, matched indexes); longest wins."""
        index = self._phrases()
        found = []
        for i, tok in enumerate(sent):
            if not tok.word or tok.name:
                continue
            keys = {tok.lower, tok.lemma} if tok.pos == "VERB" else {tok.lower}
            for key in keys:
                for phrase in index.get(key, ()):
                    matched = self._match(sent, i, phrase)
                    if matched:
                        found.append((i, matched[-1] + 1, phrase, matched))
        # "me di cuenta de" is "darse cuenta", not the longer "dar cuenta de"
        found.sort(key=lambda m: (
            m[2].verbal and not m[2].pronoun and m[2].reflexive != sent[m[0]].reflexive,
            -len(m[2].words), not m[2].hand, m[1] - m[0], m[0]))
        taken: set[int] = set()
        chosen = []
        for start, end, phrase, matched in found:
            if not taken & set(range(start, end)):
                taken |= set(range(start, end))
                chosen.append((start, end, phrase, matched))
        return chosen

    def _match(self, sent: list[_Tok], i: int, phrase: _Phrase) -> list[int] | None:
        head = sent[i]
        if phrase.verbal:
            if head.pos != "VERB" or head.lemma != phrase.head:
                return None
            if phrase.pronoun:  # "lo pasamos bien", "se lo pensó dos veces"
                clitics = self._clitics_of(sent, i)
                if phrase.pronoun not in clitics or phrase.reflexive and not _REFLEXIVES.keys() & clitics:
                    return None
            elif phrase.reflexive and not head.agreeing:
                return None
        elif head.lower != phrase.words[0]:
            return None
        matched, j = [i], i
        for n, word in enumerate(phrase.words[1:], 1):
            j += 1
            gap = 0
            while j < len(sent) and sent[j].word and not _is_word(sent[j], word):
                filler = sent[j].lower in _GAP_WORDS or sent[j].pos == "ADV" or sent[j].lower in _SUBJECTS
                if n > 1 or not phrase.verbal or gap == 2 or not filler:
                    return None
                j += 1
                gap += 1
            if j >= len(sent) or not sent[j].word or sent[j].clitics:
                return None  # "quiero decírtelo" is not "querer decir"
            matched.append(j)
        if phrase.verbal and len(phrase.words) == 2 and phrase.words[1] in _PREPOSITION_TAILS:
            following = sent[j + 1] if j + 1 < len(sent) else None  # "volver a casa" is not "volver a"
            if not following or not (following.morph.verb_form == "Inf"
                                     or phrase.words[1] == "en" and following.lower == "que"):
                return None
        return matched if sent[j].cue == head.cue else None

    # --- units -------------------------------------------------------------------------------------------

    def _units(self, cues: list[Cue], sent: list[_Tok]) -> list[Unit]:
        units, covered = [], set()
        for start, end, phrase, matched in self._match_phrases(sent):
            covered.update(range(start, end))
            units.append(self._phrase_unit(cues[sent[start].cue], sent, start, end, phrase, matched))
        auxiliaries = {
            k for k, tok in enumerate(sent[:-1])
            if tok.pos == "VERB" and tok.lemma == "haber" and sent[k + 1].morph.verb_form == "Part"
        }
        units.extend(self._word_unit(cues[tok.cue], tok, k in auxiliaries)
                     for k, tok in enumerate(sent) if tok.word and k not in covered)
        for k in auxiliaries:
            sent[k].pos = "AUX"
        return units

    def _phrase_unit(self, cue: Cue, sent: list[_Tok], start: int, end: int, phrase: _Phrase,
                     matched: list[int]) -> Unit:
        first, last, head = sent[start], sent[end - 1], sent[start]
        content = [sent[k] for k in matched if sent[k].lower not in _FUNCTION_WORDS] \
            or [sent[k] for k in matched]
        zipfs = [self.lexicon.lemma_zipf(t.lemma, t.pos) or self.lexicon.zipf(t.lower) for t in content]
        zipf = difficulty.phrase_zipf(zipfs, verbal=phrase.verbal)
        unit = Unit(
            id=f"{cue.id}:{first.i}-{last.i + 1}", cue_id=cue.id, token_start=first.i, token_end=last.i + 1,
            surface=cue.text[first.start:last.end], key=f"phrase:{phrase.canonical}", kind="phrase",
            lemma=phrase.canonical, pos="VERB" if phrase.verbal else "ADV",
            dictionary_form=phrase.canonical, zipf=zipf, z_eff=zipf,
            difficulty=difficulty.word_difficulty(zipf),
        )
        if phrase.verbal:
            unit.morph = head.morph.model_copy()
            unit.form_key = difficulty.form_key(head.morph, head.irregular)
            unit.form_difficulty = self._form_difficulty(head)
        return unit

    def _senses_used(self, lemma: str, pos: str, reflexive: bool) -> list:
        """The senses that apply here: "marcharse" is to leave, so it is not the cognate "to march"."""
        senses = self.lexicon.senses(lemma, pos)
        pronominal = [s for s in senses if {"reflexive", "pronominal"} & set(s.tags)]
        return pronominal if reflexive and pronominal else senses

    def _zipf_of(self, lemma: str, pos: str) -> float:
        """A lemma known as one part of speech is known as the other ("rojo" noun and adjective)."""
        of_pos = self.lexicon.lemma_zipf(lemma, pos)
        content = pos in ("NOUN", "VERB", "ADJ", "ADV")
        return max(of_pos, self.lexicon.lemma_zipf(lemma)) if content else of_pos

    def _form_difficulty(self, tok: _Tok) -> float:
        return difficulty.form_difficulty(
            tok.morph, irregular=tok.irregular, surface_zipf=self.lexicon.zipf(tok.lower),
            lemma_zipf=self.lexicon.lemma_zipf(tok.lemma, "VERB"), clitics=len(tok.clitics))

    def _word_unit(self, cue: Cue, tok: _Tok, auxiliary: bool) -> Unit:
        lemma, pos = tok.lemma, tok.pos
        content = pos in ("NOUN", "VERB", "ADJ", "ADV")
        zipf = 0.0 if pos in ("PROPN", "NUM") else self._zipf_of(lemma, pos)
        zipf = zipf or self.lexicon.zipf(tok.lower)
        other_noun = any(e.pos == pos and e.lemma != lemma for e in tok.entries)
        if pos == "NOUN" and lemma == tok.lower and other_noun:
            zipf = max(zipf, self.lexicon.zipf(tok.lower))  # "tía": its counts went to "tío"
        false_friend = content and self.lexicon.is_false_friend(lemma)
        cognate = content and not false_friend and lemma not in _FUNCTION_WORDS \
            and _is_cognate(lemma, pos, self._senses_used(lemma, pos, tok.reflexive))
        z_eff = difficulty.z_effective(zipf, lemma, pos, cognate=cognate, false_friend=false_friend)
        dictionary_form = f"{lemma}se" if tok.reflexive else lemma
        unit = Unit(
            id=f"{cue.id}:{tok.i}-{tok.i + 1}", cue_id=cue.id, token_start=tok.i, token_end=tok.i + 1,
            surface=cue.text[tok.start:tok.end], key=f"{lemma}|{pos}", lemma=lemma, pos=pos,
            dictionary_form=dictionary_form, morph=tok.morph, zipf=zipf, z_eff=z_eff,
            difficulty=difficulty.word_difficulty(z_eff), cognate=cognate, false_friend=false_friend,
        )
        if pos == "VERB":
            unit.form_key = difficulty.form_key(tok.morph, tok.irregular)
            unit.form_difficulty = self._form_difficulty(tok)
        unit.skip_reason = "function" if auxiliary else self._skip_reason(tok, unit)
        return unit

    def _skip_reason(self, tok: _Tok, unit: Unit) -> str | None:
        if unit.pos == "PROPN":
            return "propn"
        if unit.pos == "NUM":
            return "number"
        if unit.pos == "INTJ":
            return "intj"
        if unit.pos in ("DET", "PRON", "ADP", "CCONJ", "SCONJ") or tok.lower in _ABBREVIATIONS or (
                unit.pos == "ADV" and tok.lower in _FUNCTION_WORDS):
            return "function"
        if unit.pos == "VERB" and unit.form_difficulty >= difficulty.FORM_HARD:
            return None
        if unit.cognate:
            return "cognate"
        if self._frequent is None:
            self._frequent = self.lexicon.zipf_at_rank(FREQUENT_RANK)
        if self._frequent and self._zipf_of(unit.lemma, unit.pos) >= self._frequent:
            return "frequent"
        return None


def _is_word(tok: _Tok, word: str) -> bool:
    return tok.lower == word or tok.lemma == word and tok.pos in ("NOUN", "ADJ", "VERB")


def _elongated(word: str) -> bool:
    return re.search(r"([^\W\d_])\1\1", word) is not None


def _candidates(entries: list) -> dict[tuple[str, str], list]:
    """Readings by (lemma, part of speech), without names and junk when there are others."""
    usable = [e for e in entries if e.pos != "PROPN" and e.lemma == e.lemma.lower()] or entries
    usable = [e for e in usable if e.pos != "PHRASE"] or usable
    out: dict[tuple[str, str], list] = {}
    for entry in usable:
        out.setdefault((entry.lemma, entry.pos), []).append(entry)
    return out


_PAIRS = tuple(("se", b) for b in ("me", "te", "nos", "os", "lo", "la", "le", "los", "las", "les")) + tuple(
    (a, b) for a in ("me", "te", "nos", "os") for b in ("lo", "la", "le", "los", "las", "les")
) + (("te", "me"), ("te", "nos"), ("os", "me"), ("os", "nos"))
_SINGLES = tuple((c,) for c in ("me", "te", "se", "nos", "os", "lo", "la", "le", "los", "las", "les"))


def _enclitic_splits(word: str):
    for group in (_PAIRS, _SINGLES):
        found = []
        for clitics in group:
            suffix = "".join(clitics)
            if word.endswith(suffix) and len(word) > len(suffix):
                found.append((word[: -len(suffix)], clitics))
        if found:
            yield found


def _stem_variants(stem: str, clitics: tuple[str, ...]):
    """The verb form behind a stem: accents move, and "vámonos" and "sentaos" drop a letter."""
    plain = stem.translate(_UNACCENT)
    variants = [(stem, None), (plain, None)]
    if clitics[0] in ("nos", "se") and stem.endswith("mo"):
        variants += [(stem + "s", "s"), (plain + "s", "s")]
    if clitics[0] == "os":
        variants += [(stem + "d", "d"), (plain + "d", "d")]
    return dict.fromkeys(variants)


def _takes(entry, clitics: tuple[str, ...], restored: str | None) -> bool:
    """Whether pronouns can be attached to this verb form."""
    morph = entry.morph
    if morph.verb_form in ("Inf", "Ger"):
        return restored is None
    if morph.verb_form != "Fin":
        return False
    slot = (morph.person, morph.number)
    command = morph.mood == "Imp" or (
        morph.mood == "Sub" and morph.tense == "Pres" and (morph.person == 3 or slot == (1, "Plur"))
    ) or (morph.mood == "Ind" and morph.tense == "Pres" and slot == (1, "Plur"))
    if not command:
        return False
    first = clitics[0]
    if slot == (1, "Plur"):
        return restored == ("s" if first in ("nos", "se") else None) and first != "os"
    if slot == (2, "Plur"):
        if first == "os":
            return restored == "d" or entry.form == "id"
        return restored is None
    if restored is not None or first == "os":
        return False
    if first == "te":
        return morph.person == 2
    if first == "se" and len(clitics) == 1:
        return morph.person == 3
    return True


def _accent_fits(accented: bool, entry, variant: str, clitics: tuple[str, ...]) -> bool:
    """Spanish writes an accent when attached pronouns move the stress back ("animales" is no command)."""
    if accented:
        return True
    if entry.morph.verb_form == "Ger":
        return False
    if len(clitics) > 1:
        return False
    if (entry.morph.person, entry.morph.number) == (2, "Plur"):
        return True  # "sentaos", "decidme": the stress stays put
    return entry.morph.verb_form == "Inf" or len(re.findall(r"[aeiouáéíóúü]+", variant)) < 2
