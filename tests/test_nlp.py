"""Analyzer tests: logic against a small in-memory lexicon, behaviour against the real one when present."""

from pathlib import Path

import pytest

from spanglisher.lexicon import FormEntry, Lexicon, Sense
from spanglisher.models import Cue, Morph
from spanglisher.nlp import Analyzer
from spanglisher.subs import load

ROOT = Path(__file__).parent.parent
DB = ROOT / "data" / "lexicon.sqlite"
FIXTURES = Path(__file__).parent / "fixtures"

MOODS = {"Ind", "Sub", "Imp", "Cnd"}


def morph_of(spec: str) -> Morph:
    """ "Ind.Past.1p", "Sub.Imp.2s", "Imp.2p", "Cnd.3s", "Inf", "Ger", "Part", "p" (plural noun)."""
    if spec in ("Inf", "Ger", "Part"):
        return Morph(verb_form=spec)
    if spec in ("", "s", "p"):
        return Morph(number={"s": "Sing", "p": "Plur"}.get(spec))
    *head, slot = spec.split(".")
    tense = head[1] if len(head) > 1 else None
    return Morph(verb_form="Fin", mood=head[0], tense=tense, person=int(slot[0]),
                 number={"s": "Sing", "p": "Plur"}[slot[1]])


def code(morph: Morph) -> str:
    """The inverse of `morph_of` for verbs."""
    if morph.verb_form != "Fin":
        return morph.verb_form or ""
    tense = None if morph.mood in ("Cnd", "Imp") else morph.tense
    return ".".join(p for p in (morph.mood, tense, f"{morph.person}{morph.number[0].lower()}") if p)


class FakeLexicon:
    """The parts of the Lexicon interface the analyzer uses, filled by hand."""

    def __init__(self):
        self._forms: dict[str, list[FormEntry]] = {}
        self._senses: dict[tuple[str, str], list[Sense]] = {}
        self._zipf: dict[tuple[str, str], float] = {}
        self._phrases: dict[str, str] = {}

    def add(self, lemma, pos, zipf, *glosses, forms=(), irregular=False, reflexive=""):
        self._zipf[lemma, pos] = zipf
        senses = [Sense(g, ()) for g in glosses]
        if reflexive:
            senses.append(Sense(reflexive, ("reflexive",)))
        self._senses[lemma, pos] = senses
        for form, spec in forms:
            entry = FormEntry(form, lemma, pos, morph_of(spec), irregular, False)
            self._forms.setdefault(form, []).append(entry)

    def forms(self, form):
        return list(self._forms.get(form.lower(), []))

    def senses(self, lemma, pos=None):
        return [s for (name, p), senses in self._senses.items() if name == lemma and pos in (None, p)
                for s in senses]

    def lemma_zipf(self, lemma, pos=None):
        return max((z for (name, p), z in self._zipf.items() if name == lemma and pos in (None, p)),
                   default=0.0)

    def zipf(self, surface):
        entries = self.forms(surface)
        return max((self.lemma_zipf(e.lemma, e.pos) for e in entries), default=1.0) - 1

    def zipf_at_rank(self, rank):
        return 5.9

    def phrases(self):
        return dict(self._phrases)

    def is_false_friend(self, lemma):
        return lemma == "embarazado"


def fake_lexicon() -> FakeLexicon:
    lex = FakeLexicon()
    v = "VERB"
    lex.add("dar", v, 6.5, "to give", reflexive="to realize", irregular=True, forms=[
        ("dar", "Inf"), ("da", "Ind.Pres.3s"), ("da", "Imp.2s"), ("dimos", "Ind.Past.1p"), ("dando", "Ger")])
    lex.add("echar", v, 4.9, "to throw", forms=[("echar", "Inf"), ("echo", "Ind.Pres.1s")])
    lex.add("decir", v, 6.9, "to say", irregular=True, forms=[("decir", "Inf"), ("dije", "Ind.Past.1s")])
    lex.add("querer", v, 6.7, "to want", irregular=True, forms=[("quiero", "Ind.Pres.1s")])
    lex.add("ir", v, 7.0, "to go", reflexive="to leave", irregular=True, forms=[
        ("ir", "Inf"), ("vamos", "Ind.Pres.1p"), ("va", "Ind.Pres.3s"), ("vais", "Ind.Pres.2p"),
        ("id", "Imp.2p")])
    lex.add("sentar", v, 4.5, "to seat", reflexive="to sit down", forms=[("sentad", "Imp.2p")])
    lex.add("callar", v, 4.4, "to silence", reflexive="to be quiet", forms=[("callad", "Imp.2p")])
    lex.add("estar", v, 7.2, "to be", irregular=True, forms=[
        ("estaba", "Ind.Imp.3s"), ("estaba", "Ind.Imp.1s"), ("está", "Ind.Pres.3s"), ("está", "Imp.2s")])
    lex.add("vender", v, 4.8, "to sell", reflexive="to sell out", forms=[("venden", "Ind.Pres.3p")])
    lex.add("ver", v, 6.8, "to see", reflexive="to look", irregular=True, forms=[
        ("ver", "Inf"), ("vi", "Ind.Past.1s")])
    lex.add("poner", v, 6.0, "to put", reflexive="to become", forms=[("poner", "Inf")])
    lex.add("tener", v, 7.0, "to have", irregular=True, forms=[
        ("tengo", "Ind.Pres.1s"), ("tuvierais", "Sub.Imp.2p")])
    lex.add("llegar", v, 6.0, "to arrive", forms=[
        ("llegues", "Sub.Pres.2s"), ("llegue", "Sub.Pres.1s"), ("llegue", "Sub.Pres.3s"),
        ("llegue", "Imp.3s")])
    lex.add("llamar", v, 5.7, "to call", reflexive="to be called", forms=[
        ("llamas", "Ind.Pres.2s"), ("llamo", "Ind.Pres.1s")])
    lex.add("pasar", v, 6.2, "to pass", forms=[
        ("pasar", "Inf"), ("pasamos", "Ind.Pres.1p"), ("pasamos", "Ind.Past.1p")])
    lex.add("ser", v, 7.4, "to be", irregular=True, forms=[("es", "Ind.Pres.3s")])
    lex.add("contar", v, 5.2, "to count", forms=[("cuenta", "Ind.Pres.3s"), ("cuenta", "Imp.2s")])
    lex.add("valer", v, 5.6, "to be worth", forms=[("vale", "Ind.Pres.3s")])
    lex.add("cuenta", "NOUN", 5.5, "bill", forms=[("cuenta", "s")])
    lex.add("piso", "NOUN", 4.6, "flat", forms=[("pisos", "p")])
    lex.add("casa", "NOUN", 6.0, "house", forms=[("casa", "s")])
    lex.add("cine", "NOUN", 4.9, "cinema", forms=[("cine", "s")])
    lex.add("situación", "NOUN", 5.2, "situation", forms=[("situación", "s")])
    lex.add("terrible", "ADJ", 4.8, "terrible", forms=[("terrible", "s")])
    lex.add("embarazado", "ADJ", 4.2, "pregnant", forms=[("embarazada", "s")])
    lex.add("mismo", "ADJ", 6.2, "same", forms=[("mismo", "s")])
    adverbs = {"demasiado": 5.6, "tarde": 5.5, "mucho": 6.4, "ahora": 6.5, "ayer": 5.3, "bien": 6.5,
               "pronto": 5.4}
    for word, zipf in adverbs.items():
        lex.add(word, "ADV", zipf, word, forms=[(word, "")])
    lex._phrases = {"darse cuenta": "to realize", "echar de menos": "to miss", "pasarlo bien": "to have fun",
                    "me llamo": "my name is"}
    return lex


@pytest.fixture(scope="module")
def fake():
    return Analyzer(fake_lexicon())


def analyze(analyzer, *lines, gap_ms=5000):
    """One cue per line, `gap_ms` apart."""
    cues = [Cue(id=i, start_ms=i * (2000 + gap_ms), end_ms=i * (2000 + gap_ms) + 2000, text=text)
            for i, text in enumerate(lines, 1)]
    return analyzer.analyze(cues)


def unit_at(cues, units, surface):
    """The unit that covers the first token spelled `surface`."""
    for cue in cues:
        for token in cue.tokens:
            if token.text == surface:
                return token, next(u for u in units
                                   if u.cue_id == cue.id and u.token_start <= token.i < u.token_end)
    raise AssertionError(f"no token {surface!r}")


def assert_covered(cues, units):
    for cue in cues:
        owners = [[u for u in units if u.cue_id == cue.id and u.token_start <= t.i < u.token_end]
                  for t in cue.tokens]
        for token, owner in zip(cue.tokens, owners, strict=True):
            assert cue.es[token.start:token.end] == token.text
            assert len(owner) == (1 if token.is_word else 0), (cue.es, token.text, [u.surface for u in owner])
    for u in units:
        cue = next(c for c in cues if c.id == u.cue_id)
        first, last = cue.tokens[u.token_start], cue.tokens[u.token_end - 1]
        assert u.surface == cue.es[first.start:last.end]
        assert u.id == f"{u.cue_id}:{u.token_start}-{u.token_end}"


FAKE_LINES = (
    "Nos dimos cuenta demasiado tarde.", "Te echo mucho de menos.", "Dámelo ahora mismo.",
    "- ¿Vais al cine?\n- Vale, vamos.", "¿Nos dimos\ncuenta?", "Estaba dándoselo... a Marta (5), ¡uf!",
)


def test_offsets_and_exactly_one_unit_per_word(fake):
    cues, units = analyze(fake, *FAKE_LINES)
    assert [c.es for c in cues] == list(FAKE_LINES)
    assert_covered(cues, units)


@pytest.mark.parametrize("line, surface, lemma, dictionary_form, form", [
    ("Dámelo ahora mismo.", "Dámelo", "dar", "dar", "Imp.2s"),
    ("Vámonos ya.", "Vámonos", "ir", "irse", "Imp.1p"),
    ("Sentaos y callaos.", "Sentaos", "sentar", "sentarse", "Imp.2p"),
    ("Sentaos y callaos.", "callaos", "callar", "callarse", "Imp.2p"),
    ("Idos ya.", "Idos", "ir", "irse", "Imp.2p"),
    ("Estaba dándoselo.", "dándoselo", "dar", "dar", "Ger"),
    ("Quiero decírtelo.", "decírtelo", "decir", "decir", "Inf"),
    ("Tengo que irme.", "irme", "ir", "irse", "Inf"),
    ("Quiero verte.", "verte", "ver", "ver", "Inf"),
    ("Se lo dije.", "dije", "decir", "decir", "Ind.Past.1s"),
    ("Se venden pisos.", "venden", "vender", "vender", "Ind.Pres.3p"),
    ("Me voy a ir.", "ir", "ir", "irse", "Inf"),
    ("Se va a poner.", "poner", "poner", "ponerse", "Inf"),
    ("Se va a poner.", "va", "ir", "ir", "Ind.Pres.3s"),
])
def test_clitics_and_pronominal_verbs(fake, line, surface, lemma, dictionary_form, form):
    token, unit = unit_at(*analyze(fake, line), surface)
    assert (token.lemma, unit.dictionary_form, code(unit.morph)) == (lemma, dictionary_form, form)
    assert unit.surface == surface  # one token for display


@pytest.mark.parametrize("line, surface, canonical, form", [
    ("Nos dimos cuenta demasiado tarde.", "dimos cuenta", "darse cuenta", "Ind.Past.1p"),
    ("Te echo de menos.", "echo de menos", "echar de menos", "Ind.Pres.1s"),
    ("Te echo mucho de menos.", "echo mucho de menos", "echar de menos", "Ind.Pres.1s"),
    ("Nos lo pasamos bien.", "pasamos bien", "pasarlo bien", None),
])
def test_phrases(fake, line, surface, canonical, form):
    cues, units = analyze(fake, line)
    [phrase] = [u for u in units if u.kind == "phrase"]
    assert (phrase.surface, phrase.key, phrase.dictionary_form) == (surface, f"phrase:{canonical}", canonical)
    assert phrase.skip_reason is None and phrase.form_key
    if form:
        assert code(phrase.morph) == form
    assert_covered(cues, units)


@pytest.mark.parametrize("lines", [("Pasamos bien la noche.",), ("Nos dimos", "cuenta."), ("Dimos cuenta.",)])
def test_no_phrase_without_its_pronoun_or_across_cues(fake, lines):
    _, units = analyze(fake, *lines, gap_ms=100)
    assert [u.dictionary_form for u in units if u.kind == "phrase"] == []


def test_phrasebook_sentences_and_abbreviations_are_not_glossed_as_units(fake):
    cues, units = analyze(fake, "Me llamo, Sra. Marta.")
    assert [u.kind for u in units] == ["word"] * 4
    assert unit_at(cues, units, "llamo")[1].dictionary_form == "llamarse"
    assert unit_at(cues, units, "Sra")[1].skip_reason == "function"


def test_merged_sentence_keeps_cue_mapping(fake):
    cues, units = analyze(fake, "Quiero que", "llegue pronto.", gap_ms=200)
    token, unit = unit_at(cues, units, "llegue")
    assert (unit.cue_id, code(unit.morph), token.start) == (2, "Sub.Pres.3s", 0)
    assert_covered(cues, units)


def test_long_gap_ends_the_sentence(fake):
    _, unit = unit_at(*analyze(fake, "Quiero que", "llegue pronto.", gap_ms=3000), "llegue")
    assert code(unit.morph) == "Imp.3s"  # alone, "llegue pronto" is a polite command


def test_skip_reasons(fake):
    cues, units = analyze(fake, "Ayer vi a Marta en el cine, ¡uf!", "Son 5 o dos.",
                          "La situación es terrible.", "Está embarazada.", "Tengo cuenta.",
                          "Si tuvierais casa...")
    reasons = {u.surface: u.skip_reason for u in units}
    assert reasons["Marta"] == "propn"
    assert reasons["5"] == reasons["dos"] == "number"
    assert reasons["uf"] == "intj"
    assert reasons["a"] == reasons["en"] == reasons["el"] == "function"
    assert reasons["situación"] == reasons["terrible"] == "cognate"
    assert reasons["Tengo"] == reasons["es"] == "frequent"
    assert reasons["tuvierais"] is None  # very common verb, hard form
    _, pregnant = unit_at(cues, units, "embarazada")
    assert pregnant.false_friend and not pregnant.cognate and pregnant.skip_reason is None
    _, situation = unit_at(cues, units, "situación")
    assert situation.zipf == 5.2 and situation.z_eff > situation.zipf and situation.cognate


@pytest.mark.parametrize("line, form", [("Pasamos bien.", "Ind.Pres.1p"), ("Ayer pasamos.", "Ind.Past.1p")])
def test_past_time_word_picks_the_preterite(fake, line, form):
    assert code(unit_at(*analyze(fake, line), "Pasamos" if "Pasamos" in line else "pasamos")[1].morph) == form


def test_recurrence_counts_keys_in_the_episode(fake):
    _, units = analyze(fake, "Nos dimos cuenta.", "Ayer nos dimos cuenta.", "Ayer.")
    counts = {u.key: u.recurrence for u in units}
    assert counts["phrase:darse cuenta"] == 2 and counts["ayer|ADV"] == 2


# --- the real lexicon ----------------------------------------------------------------------------

needs_db = pytest.mark.skipif(not DB.is_file(), reason="data/lexicon.sqlite not built")


@pytest.fixture(scope="module")
def real():
    return Analyzer(Lexicon(DB))


# line, then surface=dictionary_form:form for every verb that is checked
COLLOQUIAL = [
    ("¿Adónde vais a estas horas?", "vais=ir:Ind.Pres.2p"),
    ("Dábamos caramelos sin saber qué hacer.", "Dábamos=dar:Ind.Imp.1p saber=saber:Inf"),
    ("Te echo de menos, tía.", "echo=echar de menos:Ind.Pres.1s"),
    ("¡Vámonos de aquí ya!", "Vámonos=irse:Imp.1p"),
    ("Dámelo ahora mismo, por favor.", "Dámelo=dar:Imp.2s"),
    ("Tengo que irme, que mañana madrugo.", "irme=irse:Inf madrugo=madrugar:Ind.Pres.1s"),
    ("Quiero decírtelo antes de que te vayas.", "decírtelo=decir:Inf vayas=irse:Sub.Pres.2s"),
    ("Sentaos y callaos un momento.", "Sentaos=sentarse:Imp.2p callaos=callarse:Imp.2p"),
    ("Estaba dándoselo cuando llegaste.", "dándoselo=dar:Ger llegaste=llegar:Ind.Past.2s"),
    ("No os preocupéis, ya lo arreglaremos.",
     "preocupéis=preocuparse:Sub.Pres.2p arreglaremos=arreglar:Ind.Fut.1p"),
    ("Cómetelo todo o no sales.", "Cómetelo=comerse:Imp.2s sales=salir:Ind.Pres.2s"),
    ("Ojalá no hubiéramos venido.", "hubiéramos=haber:Sub.Imp.1p venido=venir:Part"),
    ("Venid aquí, que os voy a enseñar una cosa.", "Venid=venir:Imp.2p enseñar=enseñar:Inf"),
    ("Se me ha olvidado el paraguas en casa.", "olvidado=olvidarse:Part"),
    ("Aquí se come de maravilla.", "come=comer:Ind.Pres.3s"),
    ("Os vais a enterar.", "vais=ir:Ind.Pres.2p enterar=enterarse:Inf"),
    ("No os vayáis todavía.", "vayáis=irse:Sub.Pres.2p"),
    ("Si vinierais mañana, comeríamos juntos.", "vinierais=venir:Sub.Imp.2p comeríamos=comer:Cnd.1p"),
    ("Marchaos de aquí.", "Marchaos=marcharse:Imp.2p"),
    ("Cuando llegues, pégame un toque.", "llegues=llegar:Sub.Pres.2s"),
    ("Me encantaría que vinierais a cenar.", "encantaría=encantar:Cnd.3s vinierais=venir:Sub.Imp.2p"),
    ("Anoche salimos y acabamos a las tantas.", "salimos=salir:Ind.Past.1p acabamos=acabar:Ind.Past.1p"),
]

# line, word, dictionary_form, part of speech
HOMOGRAPHS = [
    ("Como pizza todos los viernes.", "Como", "comer", "VERB"),
    ("Como mucho, vengo mañana.", "Como", "como", "ADP"),
    ("Para mí, no.", "Para", "para", "ADP"),
    ("¡Para ya!", "Para", "parar", "VERB"),
    ("Sobre la mesa.", "Sobre", "sobre", "ADP"),
    ("Hay un sobre para ti.", "sobre", "sobre", "NOUN"),
    ("Mi casa está cerca.", "casa", "casa", "NOUN"),
    ("Se casa en junio.", "casa", "casarse", "VERB"),
    ("Vino ayer.", "Vino", "venir", "VERB"),
    ("Bebe mucho vino.", "vino", "vino", "NOUN"),
    ("Fue muy bonito.", "Fue", "ser", "VERB"),
    ("Se fue a casa.", "fue", "irse", "VERB"),
    ("No lo sé.", "sé", "saber", "VERB"),
    ("Sé bueno.", "Sé", "ser", "VERB"),
    ("La niña nada muy bien.", "nada", "nadar", "VERB"),
    ("Era tarde.", "Era", "ser", "VERB"),
    ("Estoy solo.", "solo", "solo", "ADJ"),
    ("Solo quiero hablar.", "Solo", "solo", "ADV"),
    ("Traje el pan.", "Traje", "traer", "VERB"),
    ("Lleva un traje.", "traje", "traje", "NOUN"),
    ("Pide la cuenta.", "cuenta", "cuenta", "NOUN"),
    ("Cuenta conmigo.", "Cuenta", "contar", "VERB"),
    ("El gato está bajo la cama.", "bajo", "bajo", "ADP"),
    ("Me bajo aquí.", "bajo", "bajarse", "VERB"),
    ("La casa es muy cara.", "cara", "caro", "ADJ"),
    ("Tiene la cara sucia.", "cara", "cara", "NOUN"),
    ("Mira, no lo sé.", "Mira", "mirar", "VERB"),
    ("Vale, vale.", "Vale", "vale", "INTJ"),
    ("¿Cuánto vale esto?", "vale", "valer", "VERB"),
    ("Venga, vamos.", "Venga", "venga", "INTJ"),
    ("Que venga ya.", "venga", "venir", "VERB"),
    ("Anda ya, hombre.", "Anda", "anda", "INTJ"),
    ("Oye, ¿qué pasa?", "Oye", "oye", "INTJ"),
    ("Se oye un ruido.", "oye", "oír", "VERB"),
]


@needs_db
@pytest.mark.parametrize("line, expected", COLLOQUIAL)
def test_real_colloquial_lines(real, line, expected):
    cues, units = analyze(real, line)
    assert_covered(cues, units)
    # an entry starts at each "surface=", and a dictionary_form may contain spaces
    words = expected.split()
    entries = []
    for word in words:
        if "=" in word:
            entries.append(word)
        else:
            entries[-1] += " " + word
    for entry in entries:
        surface, rest = entry.split("=")
        dictionary_form, form = rest.split(":")
        _, unit = unit_at(cues, units, surface)
        assert (unit.dictionary_form, code(unit.morph)) == (dictionary_form, form), surface


@needs_db
@pytest.mark.parametrize("line, word, dictionary_form, pos", HOMOGRAPHS)
def test_real_homographs(real, line, word, dictionary_form, pos):
    _, unit = unit_at(*analyze(real, line), word)
    assert (unit.dictionary_form, unit.pos) == (dictionary_form, pos)


@needs_db
@pytest.mark.parametrize("line, surface, canonical", [
    ("Nos dimos cuenta demasiado tarde.", "dimos cuenta", "darse cuenta"),
    ("Te echo mucho de menos.", "echo mucho de menos", "echar de menos"),
    ("La verdad es que me da igual.", "da igual", "dar igual"),
    ("Me di cuenta de todo.", "di cuenta", "darse cuenta"),
    ("Nos lo pasamos bomba en la fiesta.", "pasamos bomba", "pasarlo bomba"),
])
def test_real_phrases(real, line, surface, canonical):
    cues, units = analyze(real, line)
    assert_covered(cues, units)
    assert (surface, canonical) in [(u.surface, u.dictionary_form) for u in units if u.kind == "phrase"]


@needs_db
def test_real_everyday_presents_are_easy_and_rare_forms_are_not(real):
    cues, units = analyze(real, "Es que tengo prisa y voy tarde.", "¿Vais o qué? Quiero saberlo.",
                          "Ojalá hubiera venido.")
    for surface in ("Es", "tengo", "voy", "Vais", "Quiero"):
        assert unit_at(cues, units, surface)[1].form_difficulty < 0.3, surface
    hubiera = unit_at(cues, units, "hubiera")[1]
    assert hubiera.form_difficulty >= 0.5 and hubiera.form_key == "Sub.Imp.irregular"


@needs_db
@pytest.mark.parametrize("name", ["dialogo_es.srt", "tos_es.srt", "sintel_es.srt"])
def test_real_fixture_files(real, name):
    source = load(FIXTURES / name)
    cues, units = real.analyze(source)
    assert [c.es for c in cues] == [c.text for c in source]
    assert_covered(cues, units)
    assert all(u.dictionary_form and u.lemma for u in units)
