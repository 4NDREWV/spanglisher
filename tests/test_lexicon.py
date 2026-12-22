import gzip
import json
import threading

import pytest

from spanglisher import lexicon_build
from spanglisher.lexicon import Lexicon, LexiconMissing
from spanglisher.lexicon_build import is_irregular


def conj(form, *tags):
    return {"form": form, "tags": list(tags), "source": "conjugation"}


def sense(gloss, *tags, **extra):
    return {"glosses": [gloss], "tags": list(tags), **extra}


def form_of(gloss, target, *tags):
    return sense(gloss, "form-of", *tags, form_of=[{"word": target}])


def entry(word, pos, senses, forms=()):
    return {"word": word, "pos": pos, "senses": senses, "forms": list(forms)}


ENTRIES = [
    entry("casa", "noun", [sense("house"), sense("shack", "Mexico")], [{"form": "casas", "tags": ["plural"]}]),
    entry("casa", "verb", [form_of("inflection of casar", "casar", "indicative", "present",
                                   "third-person", "singular")]),
    entry("casar", "verb", [sense("to marry")], [
        conj("es-conj", "inflection-template"),
        conj("casar", "infinitive"),
        conj("casa", "indicative", "present", "singular", "third-person"),
        conj("casas", "indicative", "present", "singular", "second-person"),
        conj("casé", "indicative", "preterite", "singular", "first-person"),
        conj("casás", "indicative", "present", "singular", "second-person", "with-voseo"),
        conj("he casado", "indicative", "present", "singular", "first-person"),
    ]),
    entry("dar", "verb", [sense("to give")], [
        conj("dar", "infinitive"),
        conj("doy", "indicative", "present", "singular", "first-person"),
        conj("dábamos", "indicative", "imperfect", "plural", "first-person"),
        conj("diese", "subjunctive", "imperfect", "imperfect-se", "singular", "first-person"),
        conj("dame", "combined-form", "dative", "object-first-person", "object-singular"),
    ]),
    entry("dámelo", "verb", [form_of("second-person singular imperative combined with me + lo", "dar")]),
    entry("dárselo", "verb", [form_of("infinitive of dar combined with le + lo",
                                      "dar combined with indirect object le/les", "infinitive")]),
    entry("quejarse", "verb", [sense("to complain")], [
        conj("quejarse", "infinitive"),
        conj("me quejo", "indicative", "present", "singular", "first-person"),
    ]),
    entry("gato", "noun", [sense("cat")], [{"form": "gata", "tags": ["feminine"]}]),
    entry("Ana", "name", [sense("a female given name")]),
    entry("echar de menos", "verb", [sense("to long for")]),
    entry("a bordo", "adv", [sense("aboard (on a ship)")]),
    entry("de la", "prep", [sense("of the")]),
]

FREQ = {"casa": 5000, "casas": 800, "casar": 100, "casé": 40, "dar": 900, "doy": 300, "dábamos": 10,
        "quejo": 20, "gato": 100, "ana": 500, "123": 9, "xyz": 1}


@pytest.fixture(scope="module")
def lexicon(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lex with space")
    with gzip.open(folder / "dict.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.writelines(json.dumps(e) + "\n" for e in ENTRIES)
    (folder / "freq.txt").write_text("".join(f"{w} {c}\n" for w, c in FREQ.items()), encoding="utf-8")
    out = folder / "lexicon.sqlite"
    lexicon_build.build(out, kaikki=folder / "dict.jsonl.gz", freq=folder / "freq.txt",
                        progress=lambda _: None)
    return Lexicon(out)


def test_missing(tmp_path):
    with pytest.raises(LexiconMissing, match="build-lexicon"):
        Lexicon(tmp_path / "none.sqlite")


def test_forms(lexicon):
    (dabamos,) = lexicon.forms("Dábamos")
    assert (dabamos.lemma, dabamos.pos, dabamos.morph.tense, dabamos.morph.person) == ("dar", "VERB", "Imp", 1)
    assert not dabamos.irregular and not dabamos.rare
    assert lexicon.forms("doy")[0].irregular
    assert lexicon.forms("diese")[0].rare
    assert lexicon.forms("casé")[0].morph.tense == "Past"
    assert not lexicon.forms("casás")
    assert not lexicon.forms("he")
    for form in ("dame", "dámelo"):
        (found,) = lexicon.forms(form)
        assert (found.lemma, found.morph.mood, found.morph.person, found.irregular) == ("dar", "Imp", 2, False)


def test_double_clitic_page(lexicon):
    (found,) = lexicon.forms("dárselo")
    assert (found.lemma, found.morph.verb_form, found.irregular) == ("dar", "Inf", False)


def test_most_frequent_lemma_first(lexicon):
    first = lexicon.forms("casa")[0]
    assert (first.lemma, first.pos) == ("casa", "NOUN")
    assert lexicon.lemma_zipf("casa", "NOUN") > lexicon.lemma_zipf("casar", "VERB") > 0


def test_pronominal_and_feminine(lexicon):
    assert [f.lemma for f in lexicon.forms("quejo")] == ["quejar"]
    assert lexicon.senses("quejar", "VERB")[0].tags == ("reflexive",)
    assert lexicon.forms("gata")[0].lemma == "gato"


def test_senses(lexicon):
    assert [s.gloss for s in lexicon.senses("casa")] == ["house", "shack"]
    assert lexicon.senses("casa", "VERB") == []


def test_frequencies(lexicon):
    assert lexicon.zipf("Casa") > lexicon.zipf("gato") > 0
    assert lexicon.zipf("123") == lexicon.zipf("nada") == 0.0
    assert lexicon.zipf_at_rank(1) >= lexicon.zipf_at_rank(3) > 0
    assert lexicon.zipf_at_rank(10_000) > 0
    assert lexicon.lemma_zipf("casa") >= lexicon.lemma_zipf("casa", "NOUN")
    assert lexicon.lemma_zipf("zzz") == 0.0


def test_sample(lexicon):
    sample = lexicon.sample_lemmas(0, 10, None, 3, seed=7)
    assert sample == lexicon.sample_lemmas(0, 10, None, 3, seed=7)
    assert len(sample) == 3
    assert all(pos != "PROPN" for _, pos, _ in lexicon.sample_lemmas(0, 10, None, 50, seed=1))


def test_phrases_and_false_friends(lexicon):
    phrases = lexicon.phrases()
    assert phrases["echar de menos"] == "to miss"  # the hand list wins
    assert phrases["a bordo"] == "aboard"
    assert "de la" not in phrases
    assert lexicon.is_false_friend("Embarazada") and not lexicon.is_false_friend("gato")


def test_threads(lexicon):
    found = []
    thread = threading.Thread(target=lambda: found.append(lexicon.zipf("casa")))
    thread.start()
    thread.join()
    assert found == [lexicon.zipf("casa")]


@pytest.mark.parametrize(("form", "inf", "mood", "tense", "person", "number", "irregular"), [
    ("busqué", "buscar", "Ind", "Past", 1, "Sing", False),
    ("pagué", "pagar", "Ind", "Past", 1, "Sing", False),
    ("cacé", "cazar", "Ind", "Past", 1, "Sing", False),
    ("cojo", "coger", "Ind", "Pres", 1, "Sing", False),
    ("sigo", "seguir", "Ind", "Pres", 1, "Sing", True),
    ("leyó", "leer", "Ind", "Past", 3, "Sing", False),
    ("envío", "enviar", "Ind", "Pres", 1, "Sing", False),
    ("pienso", "pensar", "Ind", "Pres", 1, "Sing", True),
    ("puedo", "poder", "Ind", "Pres", 1, "Sing", True),
    ("pido", "pedir", "Ind", "Pres", 1, "Sing", True),
    ("vais", "ir", "Ind", "Pres", 2, "Plur", True),
    ("comeréis", "comer", "Ind", "Fut", 2, "Plur", False),
    ("viviría", "vivir", "Cnd", None, 3, "Sing", False),
    ("tendría", "tener", "Cnd", None, 3, "Sing", True),
])
def test_irregular(form, inf, mood, tense, person, number, irregular):
    assert is_irregular(form, inf, "Fin", mood, tense, person, number) is irregular
