import itertools
import json
import random

import pytest
from helpers_learner import Clock, StubLexicon, build_bundle, make_learner, zipf_for

from spanglisher.decide import choose_glosses
from spanglisher.learner import sigmoid
from spanglisher.models import Morph
from spanglisher.quiz import (
    QuizNotFound,
    build_placement,
    build_quiz,
    grade_placement,
    grade_quiz,
)


@pytest.fixture(autouse=True)
def fixed_quiz_ids(monkeypatch):
    """The quiz id seeds every random choice, so fixed ids make these tests repeatable."""
    ids = itertools.count()
    monkeypatch.setattr("spanglisher.quiz.secrets.token_hex", lambda n=8: f"quiz-{next(ids)}")

PUBLIC = {"item_id", "format", "word", "sentence", "highlight", "choices"}
HARD = {
    "madrugada": "dawn", "esquina": "corner", "paquete": "package", "estantería": "shelf",
    "sartén": "frying pan", "cerradura": "lock", "bufanda": "scarf", "tejado": "roof", "hormiga": "ant",
    "escoba": "broom",
}
FAIRLY = {
    "ventana": "window", "cocina": "kitchen", "puente": "bridge", "sobrino": "nephew", "almohada": "pillow",
    "tenedor": "fork",
}


@pytest.fixture
def setup(tmp_path):
    clock = Clock()
    learner = make_learner(tmp_path, clock)
    return learner, clock, learner.lexicon


def episode(learner, episode_id="ep1", hard=HARD, fairly=FAIRLY, hard_p=0.62, fairly_p=0.8, extra=None,
            cues=()):
    # frequencies are fixed from the level start, so both episodes hold the same words
    start = learner.lexicon.zipf_at_rank(1200) - learner.theta
    words = {w: {"gloss": g, "z": zipf_for(learner, hard_p) + start} for w, g in hard.items()}
    words |= {w: {"gloss": g, "z": zipf_for(learner, fairly_p) + start} for w, g in fairly.items()}
    words |= extra or {}
    lines = [f"La {w} está aquí." for w in (*hard, *fairly)] + list(cues)
    return build_bundle(lines, words, episode_id=episode_id)


def stored(learner, quiz):
    return learner.load_quiz(quiz["quiz_id"])["items"]


def answers(learner, quiz, right):
    """`right(item)` says whether the viewer gets this question."""
    out = []
    for item in stored(learner, quiz):
        if item["format"] == "self_rating":
            choice = 0 if right(item) else 2
        else:
            choice = item["answer"] if right(item) else (item["answer"] + 1) % 4
        out.append({"item_id": item["item_id"], "choice": choice})
    return out


def glossed_words(bundle, learner):
    surfaces = {unit.id: unit.surface for unit in bundle.units}
    return {surfaces[unit_id] for unit_id, c in choose_glosses(bundle, learner).items() if c.gloss}


def test_post_quiz_shape_and_no_answer_leak(setup):
    learner, _, lexicon = setup
    bundle = episode(learner)
    quiz = build_quiz(bundle, learner, lexicon, "post")
    assert set(quiz) == {"quiz_id", "kind", "items"} and 10 <= len(quiz["items"]) <= 15
    assert all(set(item) == PUBLIC for item in quiz["items"])
    assert '"answer"' not in json.dumps(quiz)

    items = stored(learner, quiz)
    keys = [item["key"] for item in items]
    assert len(set(keys)) == len(keys)
    assert sum(item["glossed"] for item in items) == 8 and len(items) == 12
    assert {item["format"] for item in items} == {"choice", "self_rating"}
    glosses = {**HARD, **FAIRLY}
    for item in items:
        start, end = item["highlight"]
        assert item["sentence"][start:end] == item["word"]
        if item["format"] == "self_rating":
            assert item["choices"] == ["Knew it", "Vaguely", "New"] and item["answer"] is None
        else:
            assert len(set(item["choices"])) == 4
            assert item["choices"][item["answer"]] == glosses[item["word"]]
    assert len({item["answer"] for item in items if item["format"] == "choice"}) > 1  # shuffled


def test_tiny_episode_gets_a_short_quiz_with_dictionary_distractors(setup):
    learner, _, lexicon = setup
    bundle = episode(learner, hard={"paquete": "package"}, fairly={})
    [item] = build_quiz(bundle, learner, lexicon, "post")["items"]
    assert item["format"] == "choice" and len(set(item["choices"])) == 4
    assert build_quiz(build_bundle(["Sí."], {}), learner, lexicon, "post")["items"] == []


def test_distractors_are_never_synonyms_or_another_meaning(setup):
    learner, _, lexicon = setup
    lexicon.entries["banco", "NOUN"] = (4.0, "bench")
    hard = {"banco": "bank", "orilla": "the banks", "asiento": "bench", "paquete": "package",
            "esquina": "corner", "tejado": "roof"}
    for _ in range(10):
        bundle = episode(learner, hard=hard, fairly={})
        items = stored(learner, build_quiz(bundle, learner, lexicon, "post"))
        item = next(i for i in items if i["word"] == "banco")
        if item["format"] == "choice":
            assert not {"the banks", "bench"} & set(item["choices"])


def test_infinitive_answers_get_infinitive_distractors():
    from spanglisher.quiz import _wrong_glosses

    lexicon = StubLexicon()
    glosses = ["originate", "appease", "persist", "to nail", "to send", "to buy"]
    lexicon.entries = {(f"verbo{n}", "VERB"): (4.0, gloss) for n, gloss in enumerate(glosses)}
    unit = build_bundle(["freír"], {"freír": {"pos": "VERB", "gloss": "to fry", "z": 4.0}}).units[0]
    assert sorted(_wrong_glosses(unit, [], lexicon, random.Random(0))) == ["to buy", "to nail", "to send"]


def test_dictionary_cross_references_are_never_offered_as_meanings(setup):
    learner, _, lexicon = setup
    for n, note in enumerate(["misspelling of aquí", "plural of casa", "used to greet"]):
        lexicon.entries[f"ruido{n}", "NOUN"] = (4.0, note)
    bundle = episode(learner, hard={"paquete": "package"}, fairly={})
    lexicon.entries = {k: v for k, v in lexicon.entries.items() if k[0].startswith("ruido")}
    for _ in range(10):
        [item] = stored(learner, build_quiz(bundle, learner, lexicon, "post"))
        assert not any(" of " in choice or choice.startswith("used ") for choice in item["choices"])


def test_grading_scores_updates_once_and_rejects_bad_input(setup):
    learner, _, lexicon = setup
    quiz = build_quiz(episode(learner), learner, lexicon, "post")
    state = learner.export()
    with pytest.raises(ValueError):
        grade_quiz(quiz["quiz_id"], [{"item_id": quiz["items"][0]["item_id"], "choice": 9}], learner)
    assert learner.export() == state
    with pytest.raises(QuizNotFound):
        grade_quiz("nope", [], learner)

    given = answers(learner, quiz, lambda item: item["word"] != "ventana" and item["word"] in HARD)
    result = grade_quiz(quiz["quiz_id"], given, learner)
    items = {item["item_id"]: item for item in stored(learner, quiz)}
    tests = [i for i in items.values() if i["format"] != "self_rating"]
    assert result["total"] == len(tests)
    assert result["score"] == sum(i["word"] in HARD for i in tests)
    for row in result["results"]:
        item = items[row["item_id"]]
        assert row["answer"] == (item["answer"] if item["format"] != "self_rating" else 0)
    assert result["theta_after"] == learner.theta
    assert {m["direction"] for m in result["moved"]} == {"up", "down"}
    assert all(m["text"].startswith(m["word"]) for m in result["moved"])

    state = learner.export()
    assert grade_quiz(quiz["quiz_id"], answers(learner, quiz, lambda item: True), learner) == result
    assert learner.export() == state


def test_a_null_choice_counts_as_not_known_and_missing_items_are_ignored(setup):
    learner, _, lexicon = setup
    quiz = build_quiz(episode(learner), learner, lexicon, "post")
    first = next(i for i in stored(learner, quiz) if i["format"] == "choice")
    before = learner.p_known_key(first["key"], first["unit"]["z_eff"])
    result = grade_quiz(quiz["quiz_id"], [{"item_id": first["item_id"], "choice": None}], learner)
    assert (result["score"], result["total"]) == (0, 1)
    assert learner.p_known_key(first["key"], first["unit"]["z_eff"]) < before


@pytest.mark.parametrize("right", [True, False])
def test_quiz_answers_change_the_next_episodes_glosses(setup, right):
    learner, clock, lexicon = setup
    first, second = episode(learner, hard_p=0.55), episode(learner, "ep2", hard_p=0.55)
    assert glossed_words(second, learner) == set(HARD)  # before any quiz

    quiz = build_quiz(first, learner, lexicon, "post")
    asked = {item["word"] for item in quiz["items"]}
    grade_quiz(quiz["quiz_id"], answers(learner, quiz, lambda item: right), learner)
    clock.next_day()
    after = glossed_words(second, learner)
    if right:
        assert after == set(HARD) - asked
    else:
        assert after > set(HARD) and asked <= after


def test_mixed_answers_move_each_word_its_own_way(setup):
    learner, _, lexicon = setup
    first, second = episode(learner), episode(learner, "ep2")
    quiz = build_quiz(first, learner, lexicon, "post")
    probes = [i["word"] for i in stored(learner, quiz) if not i["glossed"]]
    missed = set(probes[:2])
    grade_quiz(quiz["quiz_id"], answers(learner, quiz, lambda item: item["word"] not in missed), learner)
    assert missed <= glossed_words(second, learner)
    assert not set(probes[2:]) & glossed_words(second, learner)


def test_warmup_recalls_earlier_words_and_graduates_them(setup):
    learner, clock, lexicon = setup
    first, second = episode(learner), episode(learner, "ep2", hard={}, fairly={"puerta": "door"})
    assert build_quiz(first, learner, lexicon, "warmup")["items"] == []  # nothing seen before

    quiz = build_quiz(first, learner, lexicon, "post")
    grade_quiz(quiz["quiz_id"], answers(learner, quiz, lambda item: True), learner)
    tested = {i["key"] for i in stored(learner, quiz) if i["format"] == "choice"}
    clock.next_day()
    warmup = build_quiz(second, learner, lexicon, "warmup")
    items = stored(learner, warmup)
    assert len(items) == 5 and {i["format"] for i in items} == {"choice"}
    assert {i["key"] for i in items} <= tested  # one delayed answer from being settled
    assert all(i["sentence"] for i in items)

    result = grade_quiz(warmup["quiz_id"], answers(learner, warmup, lambda item: True), learner)
    assert all(learner.is_graduated(i["key"]) for i in items)
    assert any("learned" in m["text"] for m in result["moved"])


def test_warmup_leaves_out_what_this_episodes_quiz_just_asked(setup):
    learner, _, lexicon = setup
    first, second = episode(learner), episode(learner, "ep2")
    build_quiz(first, learner, lexicon, "post")
    asked = {i["word"] for i in build_quiz(second, learner, lexicon, "post")["items"]}
    warmup = build_quiz(second, learner, lexicon, "warmup")["items"]
    assert warmup and not {i["word"] for i in warmup} & asked


def test_warmup_uses_watched_and_tapped_words_without_a_quiz(setup):
    learner, clock, lexicon = setup
    first = episode(learner)
    learner.record_tap("ep1", first.units[1], "didnt_know")
    learner.record_exposures("ep1", first.units)
    clock.next_day()
    items = build_quiz(episode(learner, "ep2", hard={}, fairly={}), learner, lexicon, "warmup")["items"]
    assert items[0]["word"] == "madrugada" and len(items) == 5  # the tapped word first
    assert items[0]["highlight"] is None and {i["word"] for i in items} <= set(HARD)


def test_missed_words_are_carried_over_with_their_sentence(setup):
    learner, clock, lexicon = setup
    quiz = build_quiz(episode(learner), learner, lexicon, "post")
    missed = [i["word"] for i in stored(learner, quiz) if i["format"] == "choice"][:3]
    grade_quiz(quiz["quiz_id"], answers(learner, quiz, lambda item: item["word"] not in missed), learner)
    clock.next_day()
    others = episode(learner, "ep2", hard={"puerta": "door"}, fairly={"techo": "ceiling"})
    items = stored(learner, build_quiz(others, learner, lexicon, "post"))
    carried = [i for i in items if i["word"] in missed]
    assert len(carried) == 2  # at most two
    assert all(i["sentence"] == f"La {i['word']} está aquí." and i["highlight"] for i in carried)


def test_a_tapped_word_without_a_meaning_is_not_asked(setup):
    learner, _, lexicon = setup
    bundle = episode(learner, hard={"paquete": "package"}, fairly={})
    learner.record_tap("ep1", bundle.units[0], "didnt_know")  # "La", a function word with no gloss
    assert [i["word"] for i in build_quiz(bundle, learner, lexicon, "post")["items"]] == ["paquete"]


def test_hard_verb_forms_are_asked_for_their_infinitive(setup):
    learner, _, lexicon = setup
    lexicon.form_map = {"fueron": ["ser", "ir"]}
    for n, lemma in enumerate(["ser", "ir", "ver", "dar", "oler", "caber", "roer"]):
        lexicon.entries[lemma, "VERB"] = (4.0 + n / 100, f"to {lemma}x")
    went = {
        "gloss": "went", "lemma": "ir", "pos": "VERB", "z": 4.0, "dictionary_form": "ir",
        "form_key": "Ind.Past.irregular", "form_difficulty": 0.9, "morph": Morph(tense="Past"),
    }
    for _ in range(10):
        bundle = episode(learner, extra={"fueron": went}, cues=["Ellos fueron."])
        items = stored(learner, build_quiz(bundle, learner, lexicon, "post"))
        [item] = [i for i in items if i["format"] == "infinitive"]
        assert item["word"] == "fueron" and item["choices"][item["answer"]] == "ir"
        assert "ser" not in item["choices"] and len(set(item["choices"])) == 4


def simulated_viewer(true_theta, seed):
    rng = random.Random(seed)

    def gets_it(item):
        known = sigmoid((item["unit"]["zipf"] - true_theta) / 0.3)
        return rng.random() < 0.25 + 0.75 * known  # an unknown word is still guessed one time in four

    return gets_it


def test_placement_moves_theta_toward_the_real_one(setup):
    learner, _, lexicon = setup
    for offset in (-0.8, 0.8):
        learner.update_settings(level="B1")
        learner.update_settings(level="A2")
        true_theta = learner.theta + offset
        quiz = build_placement(learner, lexicon)
        assert quiz["kind"] == "placement" and len(quiz["items"]) == 40
        assert all(set(i) == PUBLIC and i["format"] == "choice" for i in quiz["items"])
        assert all(i["sentence"] == "" and i["highlight"] is None for i in quiz["items"])
        assert len({i["word"] for i in quiz["items"]}) == 40
        zipfs = [i["unit"]["zipf"] for i in stored(learner, quiz)]
        assert min(zipfs) < 4.0 and max(zipfs) > 5.4 and zipfs != sorted(zipfs)

        given = answers(learner, quiz, simulated_viewer(true_theta, seed=3))
        grade = grade_placement if offset < 0 else grade_quiz  # the API shares one endpoint
        result = grade(quiz["quiz_id"], given, learner)
        error = result["theta_after"] - true_theta
        assert abs(error) < 0.7, (offset, error)  # it started 0.8 away; 40 answers leave about 0.2 rmse
        assert result["total"] == 40 and result["moved"] == []


def test_placement_words_are_clear_ones():
    from spanglisher.quiz import _placement_gloss

    lexicon = StubLexicon()
    lexicon.entries = {
        ("problema", "NOUN"): (4.6, "problem"), ("madrugada", "NOUN"): (4.6, "dawn"),
        ("como", "ADV"): (5.9, "as"), ("duro", "NOUN"): (4.7, "hardball"), ("duro", "ADJ"): (5.2, "hard"),
        ("escucha", "NOUN"): (5.2, "listening"), ("judío", "NOUN"): (4.7, "Jew"),
        ("pajero", "NOUN"): (3.1, "straw seller"), ("chiflado", "NOUN"): (3.5, "a crazy person"),
    }
    lexicon.form_map = {"escucha": ["escuchar"]}
    lexicon.vulgar = {"pajero"}
    assert _placement_gloss(lexicon, "madrugada", "NOUN") == "dawn"
    assert _placement_gloss(lexicon, "chiflado", "NOUN") == "crazy person"
    for lemma, pos in [("problema", "NOUN"), ("como", "ADV"), ("duro", "NOUN"), ("escucha", "NOUN"),
                       ("judío", "NOUN"), ("pajero", "NOUN")]:
        assert _placement_gloss(lexicon, lemma, pos) == "", lemma


def test_warmup_does_not_query_the_database_once_per_word(setup):
    learner, clock, lexicon = setup
    first = episode(learner)
    for unit in first.units:
        if unit.gloss:
            learner.save_context(unit.key, "ep1", unit)
    clock.next_day()
    statements = []
    learner._db.set_trace_callback(statements.append)
    later = episode(learner, "ep2", hard={}, fairly={})
    assert len(build_quiz(later, learner, lexicon, "warmup")["items"]) == 5
    assert len(statements) < 30  # 16 words to rank, a handful of reads
