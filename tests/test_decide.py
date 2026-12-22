import pytest
from helpers_learner import Clock, build_bundle, make_learner, zipf_for

from spanglisher import subs
from spanglisher.decide import MAX_CPS, choose_glosses, forecast
from spanglisher.models import GlossChoice, Morph
from spanglisher.render import render_srt


@pytest.fixture
def learner(tmp_path):
    return make_learner(tmp_path)


def word(learner, gloss, p_known=0.1, **spec):
    return {"gloss": gloss, "z": zipf_for(learner, p_known), **spec}


def shown(bundle, choices):
    surfaces = {unit.id: unit.surface for unit in bundle.units}
    return [surfaces[unit_id] for unit_id in choices]


def texts(bundle, choices):
    """Cue texts of the rendered file. Not read back with subs.parse, which drops [...] as sound cues."""
    blocks = render_srt(bundle, choices).strip("\n").split("\n\n")
    return [block.split("\n", 2)[2] for block in blocks]


def test_a_word_is_glossed_once_per_episode_and_twice_after_a_tap(learner):
    bundle = build_bundle(["El paquete."] * 4, {"paquete": word(learner, "package")})
    choices = choose_glosses(bundle, learner)
    assert [c.unit_id for c in choices.values()] == ["1:1-2"]
    assert texts(bundle, choices) == ["El paquete [package].", "El paquete.", "El paquete.", "El paquete."]

    learner.record_tap("ep1", bundle.units[3], "didnt_know")
    assert list(choose_glosses(bundle, learner)) == ["1:1-2", "2:1-2"]


def test_at_most_two_brackets_a_line_and_three_a_cue(learner):
    numbers = ["uno", "dos", "tres", "cuatro", "cinco", "seis"]
    words = {w: word(learner, g) for w, g in zip(numbers, "abcdef")}
    bundle = build_bundle(["uno dos tres", "cuatro cinco y después de mucho tiempo esperando seis"], words,
                          seconds=10)
    choices = choose_glosses(bundle, learner)
    assert shown(bundle, choices) == ["uno", "dos", "cuatro", "cinco", "seis"]
    for text in texts(bundle, choices):
        assert all(line.count("[") <= 2 and len(line) <= 42 for line in text.split("\n"))
    assert len(choose_glosses(bundle, learner, max_per_line=1)) < len(choices)

    long = build_bundle(["uno y luego dos y luego también tres y cuatro y cinco"], words, seconds=20)
    assert len(choose_glosses(long, learner)) == 3


def test_the_least_known_and_most_recurrent_words_win(learner):
    words = {"uno": word(learner, "a", 0.6), "dos": word(learner, "b", 0.05), "tres": word(learner, "c", 0.3)}
    bundle = build_bundle(["uno dos tres"], words)
    assert shown(bundle, choose_glosses(bundle, learner)) == ["dos", "tres"]
    bundle = build_bundle(["uno dos tres", "uno", "uno", "uno"], words)
    assert shown(bundle, choose_glosses(bundle, learner)) == ["uno", "dos"]


def test_fast_cues_get_fewer_brackets(learner):
    words = {"paquete": word(learner, "package"), "esquina": word(learner, "corner", 0.2)}
    line = "Deja el paquete en la esquina."
    # 30 characters, 40 with one bracket and 49 with both
    slow, medium, fast = (build_bundle([line], words, seconds=s) for s in (2, 1.7, 1.1))
    assert len(choose_glosses(slow, learner)) == 2
    assert shown(medium, choose_glosses(medium, learner)) == ["paquete"]
    assert choose_glosses(fast, learner) == {}
    assert len(texts(medium, choose_glosses(medium, learner))[0].replace("\n", " ")) <= MAX_CPS * 1.7


def test_no_bracket_that_would_need_a_fourth_line(learner):
    text = "Alguien dejó un paquete muy grande delante\nde la puerta de nuestra casa esta mañana, sin"
    bundle = build_bundle([text + " avisar a nadie."], {"paquete": word(learner, "package " * 3)}, seconds=60)
    assert choose_glosses(bundle, learner) == {}


def test_help_setting_changes_how_much_is_glossed(learner):
    words = {"uno": word(learner, "a", 0.4), "dos": word(learner, "b", 0.6), "tres": word(learner, "c", 0.8)}
    bundle = build_bundle(["uno", "dos", "tres"], words)
    found = {}
    for level in ("less", "default", "more"):
        learner.update_settings(help=level)
        found[level] = shown(bundle, choose_glosses(bundle, learner))
    assert found == {"less": ["uno"], "default": ["uno", "dos"], "more": ["uno", "dos", "tres"]}


def test_known_skipped_and_glossless_words_are_left_out(learner):
    words = {
        "uno": word(learner, "a"),
        "dos": word(learner, "b", skip_reason="cognate"),
        "tres": word(learner, ""),
        "cuatro": word(learner, "d"),
        "cinco": word(learner, "e", 0.99),
    }
    bundle = build_bundle(["uno", "dos", "tres", "cuatro", "cinco"], words)
    assert shown(bundle, choose_glosses(bundle, learner)) == ["uno", "cuatro"]
    learner.record_tap("ep1", bundle.units[0], "stop")
    learner.record_tap("ep1", bundle.units[4], "review")  # flagged: glossed although known
    assert shown(bundle, choose_glosses(bundle, learner)) == ["cuatro", "cinco"]


def skipped(learner, gloss, reason="frequent", **spec):
    return word(learner, gloss, 0.99, skip_reason=reason, **spec)


def test_a_word_skipped_as_probably_known_is_glossed_once_the_viewer_says_otherwise(learner):
    words = {
        "casa": skipped(learner, "house"), "hotel": skipped(learner, "hotel", "cognate"),
        "mesa": skipped(learner, "table"), "gracias": skipped(learner, "thanks", "intj"),
    }
    bundle = build_bundle(["casa", "hotel", "mesa", "gracias"], words)
    casa, hotel, _, gracias = bundle.units
    assert choose_glosses(bundle, learner) == {}
    learner.record_tap("ep0", casa, "didnt_know")
    learner.record_tap("ep0", hotel, "review")
    learner.record_tap("ep0", gracias, "didnt_know")
    learner.record_tap("ep0", gracias, "review")
    assert texts(bundle, choose_glosses(bundle, learner)) == [
        "casa [house]", "hotel [hotel]", "mesa", "gracias",
    ]
    learner.record_tap("ep0", casa, "knew")
    learner.record_tap("ep0", hotel, "stop")
    assert choose_glosses(bundle, learner) == {}


def test_a_skipped_word_missed_in_a_quiz_stays_glossed_until_learned(tmp_path):
    clock = Clock()
    learner = make_learner(tmp_path, clock)
    bundle = build_bundle(["casa"], {"casa": skipped(learner, "house")})
    [unit] = bundle.units

    def after_answering(correct):
        learner.record_answer(learner.key_of(unit), correct=correct, kind="warmup", z_eff=unit.z_eff,
                              form_key=None, episode_id="ep0")
        clock.next_day()
        return shown(bundle, choose_glosses(bundle, learner))

    assert [after_answering(c) for c in (False, True, True)] == [["casa"], ["casa"], []]


def test_a_missed_form_of_a_frequent_verb_gets_its_meaning_and_infinitive(learner):
    estar = {"lemma": "estar", "pos": "VERB", "dictionary_form": "estar"}
    words = {
        "estuvo": skipped(learner, "was", form_key="pret", form_difficulty=0.2, **estar),
        "está": skipped(learner, "is", form_key="pres", form_difficulty=0.1, **estar),
    }
    bundle = build_bundle(["estuvo", "está"], words)
    learner.record_tap("ep0", bundle.units[0], "didnt_know")
    assert learner.p_known(bundle.units[0]) > 0.9  # the verb itself still counts as known
    assert texts(bundle, choose_glosses(bundle, learner)) == ["estuvo [was; ESTAR]", "está"]


def test_uncommon_sense_of_a_frequent_word_is_glossed(learner):
    words = {"banco": word(learner, "bench", 0.999, uncommon_sense=True)}
    bundle = build_bundle(["Un banco."], words)
    assert texts(bundle, choose_glosses(bundle, learner)) == ["Un banco [bench]."]


def gave(learner, p_known=0.95, difficulty=0.8, surface="dábamos"):
    return word(
        learner, "gave each other", p_known, lemma="dar", pos="VERB", dictionary_form="darse",
        form_key="Ind.Imp.irregular", form_difficulty=difficulty, morph=Morph(tense="Imp"),
    )


def test_infinitive_with_and_without_the_gloss(learner):
    unknown = build_bundle(["Nos dábamos."], {"dábamos": gave(learner, p_known=0.2)})
    assert texts(unknown, choose_glosses(unknown, learner)) == ["Nos dábamos [gave each other; DARSE]."]
    known = build_bundle(["Nos dábamos."] * 3, {"dábamos": gave(learner)})
    choices = choose_glosses(known, learner)
    assert list(choices.values()) == [GlossChoice(unit_id="1:1-2", infinitive="DARSE")]
    assert texts(known, choices)[0] == "Nos dábamos [DARSE]."


def test_no_infinitive_for_easy_forms_or_when_it_equals_the_surface(learner):
    easy = build_bundle(["Nos dábamos."], {"dábamos": gave(learner, difficulty=0.1)})
    assert choose_glosses(easy, learner) == {}
    same = build_bundle(["Va a darse."], {"darse": gave(learner)})
    assert choose_glosses(same, learner) == {}
    learner.record_tap("ep0", easy.units[1], "didnt_know")  # lemma known, so the form was missed
    [choice] = choose_glosses(easy, learner).values()
    assert choice.infinitive == "DARSE"


def test_render_places_brackets_before_punctuation_and_after_phrases(learner):
    words = {
        "paquete": word(learner, "package"),
        "esquina": word(learner, "corner"),
        "se dio cuenta": word(learner, "realized", lemma="darse cuenta", pos="VERB",
                              dictionary_form="darse cuenta"),
    }
    cues = [
        "Deja el paquete en la esquina.",
        "¿Se dio cuenta?",
        "Nada\nque ver  aquí.",
    ]
    bundle = build_bundle(cues, words)
    out = texts(bundle, choose_glosses(bundle, learner))
    assert out == [
        "Deja el paquete [package]\nen la esquina [corner].",
        "¿Se dio cuenta [realized]?",
        "Nada\nque ver  aquí.",
    ]
    one = {bundle.units[2].id: GlossChoice(unit_id=bundle.units[2].id, gloss="package")}
    assert texts(bundle, one)[0] == "Deja el paquete [package] en la esquina."


def test_render_keeps_quotes_apostrophes_and_strips_markup(learner):
    bundle = build_bundle(['Dijo "paquete"...', "Ven pa' casa."],
                          {"paquete": word(learner, "<i>[package]</i>"), "pa": word(learner, "for")})
    out = texts(bundle, choose_glosses(bundle, learner))
    assert out == ['Dijo "paquete [package]"...', "Ven pa [for]' casa."]


def test_a_bracket_stays_on_the_line_of_its_word(learner):
    words = {"menos": word(learner, "at least")}
    bundle = build_bundle(["Os he llamado por lo menos diez veces."], words)
    lines = texts(bundle, choose_glosses(bundle, learner))[0].split("\n")
    assert len(lines) == 2 and any("menos [at least]" in line for line in lines)


def test_two_speakers_keep_their_own_lines(learner):
    words = {"paquete": word(learner, "package"), "esquina": word(learner, "corner")}
    cue = "- ¿Dónde has dejado el paquete?\n- En la esquina."
    bundle = build_bundle([cue, "-5 grados en la\ncalle."], words, seconds=10)
    out = texts(bundle, choose_glosses(bundle, learner))
    assert out[0].split("\n") == [
        "- ¿Dónde has dejado el paquete [package]?",
        "- En la esquina [corner].",
    ]
    assert out[1] == "-5 grados en la\ncalle."

    long = build_bundle(["- Han dejado otro paquete en la puerta.\n- Sí."], words, seconds=10)
    out = texts(long, choose_glosses(long, learner))[0].split("\n")
    assert out[-1] == "- Sí." and out[0].startswith("- ") and all(len(line) <= 42 for line in out)


def test_srt_keeps_timing(learner):
    bundle = build_bundle(["El paquete.", "Sí."], {"paquete": word(learner, "package")})
    cues = subs.parse(render_srt(bundle, choose_glosses(bundle, learner)), "srt")
    assert [(c.id, c.start_ms, c.end_ms) for c in cues] == [
        (c.id, c.start_ms, c.end_ms) for c in bundle.cues
    ]


def test_forecast(learner):
    bundle = build_bundle(["paquete"] + ["sí"] * 27, {"paquete": word(learner, "package")})
    choices = choose_glosses(bundle, learner)
    assert forecast(bundle, choices) == {
        "glosses": 1, "lines": 28, "lines_per_gloss": 28.0, "text": "about 1 gloss per 28 lines",
    }
    assert forecast(bundle, {})["text"] == "no glosses expected"
    assert forecast(bundle, {})["lines_per_gloss"] is None
