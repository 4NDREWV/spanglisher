import pytest

from spanglisher.inflect import dictionary_gloss, gloss_matches_form, inflect_gloss, shorten
from spanglisher.lexicon import Sense
from spanglisher.models import Morph, Unit


def unit(pos="VERB", morph=None, *, lemma="x", surface="x", kind="word", dictionary_form=None, skip=None):
    """A unit with `morph` written as "Ind.Past.3s", "Imp.2s", "Cnd.3p", "Inf", "Ger", "Part", "s", "p"."""
    spec = morph or ""
    if spec in ("Inf", "Ger", "Part"):
        values = Morph(verb_form=spec)
    elif spec in ("", "s", "p"):
        values = Morph(number={"s": "Sing", "p": "Plur"}.get(spec))
    else:
        *head, slot = spec.split(".")
        values = Morph(verb_form="Fin", mood=head[0], tense=head[1] if len(head) > 1 else None,
                       person=int(slot[0]), number={"s": "Sing", "p": "Plur"}[slot[1]])
    return Unit(id="1:0-1", cue_id=1, token_start=0, token_end=1, surface=surface, key=f"{lemma}|{pos}",
                kind=kind, lemma=lemma, pos=pos, dictionary_form=dictionary_form or lemma, morph=values,
                skip_reason=skip)


@pytest.mark.parametrize("sense, verb, short", [
    ("(transitive) to realize, to notice", True, "realize"),
    ("to look for; to seek", True, "look for"),
    ("a package, a parcel", False, "package"),
    ("to go (to move from one place to another)", True, "go"),
    ("to give someone something as a present", True, "give"),
])
def test_shorten(sense, verb, short):
    assert shorten(sense, verb=verb) == short


@pytest.mark.parametrize("sense, morph, out", [
    ("to come", "Ind.Fut.3p", "will come"),
    ("to come", "Cnd.3s", "would come"),
    ("to realize", "Ind.Past.3s", "realized"),
    ("to give", "Ind.Imp.1p", "gave"),
    ("to come", "Ger", "coming"),
    ("to do", "Part", "done"),
    ("to come", "Inf", "to come"),
    ("to sit down", "Imp.2s", "sit down"),
    ("to come", "Sub.Pres.3s", "come"),
    ("to come", "Ind.Pres.3s", "comes"),
    ("to come", "Ind.Pres.2s", "come"),
    ("to be", "Ind.Past.3s", "was"),
    ("to be", "Ind.Past.3p", "were"),
    ("to be", "Ind.Pres.1s", "am"),
    ("to look for", "Ind.Past.3s", "looked for"),
    ("to know", "Sub.Imp.1s", "knew"),
])
def test_inflect_verbs(sense, morph, out):
    assert inflect_gloss(sense, unit("VERB", morph)) == out


@pytest.mark.parametrize("sense, morph, out", [
    ("package", "p", "packages"),
    ("package", "s", "package"),
    ("the person", "p", "people"),
    ("information", "p", "information"),
    ("piece of paper", "p", "pieces of paper"),
])
def test_inflect_nouns(sense, morph, out):
    assert inflect_gloss(sense, unit("NOUN", morph)) == out


def test_other_words_are_only_shortened():
    assert inflect_gloss("slow, sluggish", unit("ADJ", "p")) == "slow"


@pytest.mark.parametrize("gloss, pos, morph", [
    ("package", "NOUN", "p"),
    ("packages", "NOUN", "s"),
    ("come", "VERB", "Ind.Past.3s"),
    ("came", "VERB", "Ind.Pres.3s"),
    ("came", "VERB", "Ind.Fut.3p"),
    ("will come", "VERB", "Ind.Past.3s"),
    ("comes", "VERB", "Ind.Pres.1s"),
    ("came", "VERB", "Imp.2s"),
    ("realize", "VERB", "Ind.Past.3s"),
    ("came", "VERB", "Inf"),
])
def test_clear_clashes_are_rejected(gloss, pos, morph):
    assert not gloss_matches_form(gloss, unit(pos, morph))


@pytest.mark.parametrize("gloss, pos, morph", [
    ("packages", "NOUN", "p"),
    ("people", "NOUN", "s"),
    ("children", "NOUN", "p"),
    ("glasses", "NOUN", "s"),
    ("homework", "NOUN", "p"),
    ("went", "VERB", "Ind.Past.3s"),
    ("put", "VERB", "Ind.Past.1s"),
    ("was going", "VERB", "Ind.Imp.1s"),
    ("would give", "VERB", "Ind.Imp.3s"),
    ("used to give", "VERB", "Ind.Imp.3s"),
    ("there was", "VERB", "Ind.Past.3s"),
    ("will come", "VERB", "Ind.Fut.3p"),
    ("am going to", "VERB", "Ind.Pres.1s"),
    ("I'm coming", "VERB", "Ind.Pres.1s"),
    ("can't", "VERB", "Ind.Pres.3s"),
    ("might come", "VERB", "Sub.Pres.3s"),
    ("let's go", "VERB", "Imp.1p"),
    ("we'd say", "VERB", "Cnd.1p"),
    ("feel like", "VERB", "Ind.Pres.3s"),
    ("have done", "VERB", "Part"),
    ("to come", "VERB", "Inf"),
])
def test_natural_glosses_are_accepted(gloss, pos, morph):
    assert gloss_matches_form(gloss, unit(pos, morph))


class Senses:
    def __init__(self, senses=None, phrases=None):
        self.table = {lemma: [Sense(g, tuple(t)) for g, *t in entries]
                      for lemma, entries in (senses or {}).items()}
        self._phrases = phrases or {}

    def senses(self, lemma, pos=None):
        return self.table.get(lemma, [])

    def phrases(self):
        return self._phrases


def test_dictionary_gloss_prefers_reflexive_senses_for_pronominal_verbs():
    lex = Senses({"poner": [("to put, to place", "transitive"), ("to become", "reflexive")]})
    plain = unit("VERB", "Ind.Past.3s", lemma="poner")
    pronominal = unit("VERB", "Ind.Past.3s", lemma="poner", dictionary_form="ponerse")
    assert dictionary_gloss(lex, plain) == "put"
    assert dictionary_gloss(lex, pronominal) == "became"


@pytest.mark.parametrize("tag", ["obsolete", "vulgar", "Mexico"])
def test_dictionary_gloss_avoids_odd_senses(tag):
    lex = Senses({"coger": [("to copulate", tag), ("to take", "transitive")]})
    assert dictionary_gloss(lex, unit("VERB", "Inf", lemma="coger")) == "to take"


def test_dictionary_gloss_follows_pointer_senses():
    lex = Senses({"quizás": [("alternative form of quizá", "alt-of")], "quizá": [("perhaps",)]})
    assert dictionary_gloss(lex, unit("ADV", lemma="quizás")) == "perhaps"


def test_dictionary_gloss_for_phrases_existentials_and_gaps():
    lex = Senses(phrases={"darse cuenta": "to realize"})
    phrase = unit("VERB", "Ind.Past.3s", lemma="darse cuenta", kind="phrase")
    assert dictionary_gloss(lex, phrase) == "realized"
    assert dictionary_gloss(lex, unit("VERB", "Ind.Imp.3s", lemma="haber", surface="había")) == "there was"
    assert dictionary_gloss(lex, unit("NOUN", "s", lemma="zzz")) == ""
    assert dictionary_gloss(lex, unit("PROPN", lemma="Marta", surface="Marta")) == "Marta"
