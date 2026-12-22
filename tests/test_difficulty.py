import pytest

from spanglisher.difficulty import (
    FORM_HARD,
    SHIFT_LIMIT,
    form_difficulty,
    form_key,
    phrase_zipf,
    word_difficulty,
    z_effective,
)
from spanglisher.models import Morph


def fin(mood, tense=None, person=3, number="Sing"):
    return Morph(verb_form="Fin", mood=mood, tense=tense, person=person, number=number)


def test_cognates_are_easier_and_false_friends_harder():
    plain = z_effective(4.0, "mesa", "NOUN")
    assert z_effective(4.0, "mesa", "NOUN", cognate=True) > plain
    assert z_effective(4.0, "mesa", "NOUN", false_friend=True) < plain
    assert z_effective(4.0, "mesa", "INTJ") > plain > z_effective(4.0, "mesa", "ADJ")
    assert z_effective(4.0, "electrodoméstico", "NOUN") < plain  # long words cost a little


@pytest.mark.parametrize("flags", [{}, {"cognate": True}, {"false_friend": True}])
def test_shifts_stay_small(flags):
    for pos in ("NOUN", "ADJ", "INTJ"):
        assert abs(z_effective(4.0, "constitucionalmente", pos, **flags) - 4.0) <= SHIFT_LIMIT
    assert z_effective(0.0, "xyz", "NOUN", false_friend=True) == 0.0


def test_word_difficulty_falls_with_frequency():
    values = [word_difficulty(z) for z in (0.0, 2.5, 3.5, 4.5, 6.0, 7.5)]
    assert values == sorted(values, reverse=True)
    assert values[0] == 1.0 and values[-1] == 0.0


def test_opaque_idiom_from_common_words_is_not_easy():
    # "echar de menos": the commonest word is "de" (7.7), the content words are far rarer
    idiom = phrase_zipf([4.9, 6.1], verbal=True)
    assert idiom < 4.9 and word_difficulty(idiom) > word_difficulty(4.9)
    assert phrase_zipf([7.0], verbal=False) <= 5.2
    assert phrase_zipf([], verbal=True) == 2.0


@pytest.mark.parametrize("morph, lemma_zipf, surface_zipf, irregular", [
    (fin("Ind", "Pres"), 7.4, 7.5, True),  # es
    (fin("Ind", "Pres", 1), 7.0, 6.5, True),  # tengo
    (fin("Ind", "Pres", 1), 7.0, 6.4, True),  # voy
    (fin("Ind", "Pres", 2, "Plur"), 7.0, 4.2, True),  # vais
    (fin("Ind", "Pres", 1), 6.7, 6.3, True),  # quiero
])
def test_everyday_present_forms_of_common_verbs_are_easy(morph, lemma_zipf, surface_zipf, irregular):
    value = form_difficulty(morph, irregular=irregular, surface_zipf=surface_zipf, lemma_zipf=lemma_zipf)
    assert value < 0.2


def test_hard_forms():
    hubiera = form_difficulty(fin("Sub", "Imp"), irregular=True, surface_zipf=5.2, lemma_zipf=7.0)
    assert hubiera >= FORM_HARD
    preterite = form_difficulty(fin("Ind", "Past"), irregular=False, surface_zipf=4.0, lemma_zipf=4.5)
    irregular = form_difficulty(fin("Ind", "Past"), irregular=True, surface_zipf=4.0, lemma_zipf=4.5)
    assert 0 < preterite < irregular < hubiera <= 1


def test_clitics_and_rare_surfaces_add_difficulty():
    command = fin("Imp", person=2)
    bare = form_difficulty(command, irregular=False, surface_zipf=4.0, lemma_zipf=5.0)
    attached = form_difficulty(command, irregular=False, surface_zipf=4.0, lemma_zipf=5.0, clitics=2)
    rare = form_difficulty(command, irregular=False, surface_zipf=2.0, lemma_zipf=6.0)
    chunk = form_difficulty(command, irregular=True, surface_zipf=5.6, lemma_zipf=6.9)  # "dime"
    assert attached > bare and rare > bare and chunk < FORM_HARD


def test_no_verb_no_form_difficulty():
    assert form_difficulty(Morph(number="Plur"), irregular=True, surface_zipf=2.0, lemma_zipf=6.0) == 0.0
    assert form_key(Morph(number="Plur"), irregular=True) is None


@pytest.mark.parametrize("morph, irregular, key", [
    (fin("Sub", "Imp"), True, "Sub.Imp.irregular"),
    (fin("Ind", "Past"), False, "Ind.Past.regular"),
    (fin("Cnd"), True, "Cnd.irregular"),
    (fin("Imp", person=2), False, "Imp.regular"),
    (Morph(verb_form="Inf"), False, "Inf.regular"),
    (Morph(verb_form="Part"), True, "Part.irregular"),
])
def test_form_key(morph, irregular, key):
    assert form_key(morph, irregular) == key
