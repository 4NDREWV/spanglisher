import itertools
import math
import random
import sqlite3
import statistics
import threading

import pytest
from helpers_learner import Clock, build_bundle, make_learner, zipf_for

from spanglisher.learner import LEVEL_RANKS, SCALE, sigmoid
from spanglisher.models import Morph


def unit_at(learner, p_known, word="paquete", **spec):
    spec.setdefault("gloss", "package")
    spec["z"] = zipf_for(learner, p_known)
    bundle = build_bundle([f"Deja {word} aquí."], {word: spec})
    return next(u for u in bundle.units if u.surface == word)


def answer(learner, unit, correct, kind="post", **extra):
    learner.record_answer(
        learner.key_of(unit), correct=correct, kind=kind, z_eff=unit.z_eff, form_key=unit.form_key,
        episode_id="ep1", **extra,
    )


def test_theta_starts_at_the_level_rank_and_p_known_is_the_logistic(tmp_path):
    learner = make_learner(tmp_path)
    assert learner.theta == learner.lexicon.zipf_at_rank(1200)
    assert learner.p_known(unit_at(learner, 0.5)) == pytest.approx(0.5)
    one_scale_up = build_bundle(["x"], {"x": {"z": learner.theta + SCALE, "gloss": "x"}}).units[0]
    assert learner.p_known(one_scale_up) == pytest.approx(sigmoid(1))


def test_level_change_resets_theta_but_keeps_word_evidence_and_help_does_not(tmp_path):
    learner = make_learner(tmp_path)
    tapped = unit_at(learner, 0.9)
    learner.record_tap("ep1", tapped, "didnt_know")
    answer(learner, unit_at(learner, 0.9, "esquina"), False, kind="warmup")
    moved = learner.theta
    assert moved > learner.lexicon.zipf_at_rank(1200)

    learner.update_settings(help="more", level="A2")  # same level: theta stays
    assert learner.theta == moved
    learner.update_settings(level="B2")
    assert learner.theta == learner.lexicon.zipf_at_rank(LEVEL_RANKS["B2"])
    assert learner.p_known(tapped) < 0.5
    assert learner.settings.help == "more"
    with pytest.raises(ValueError):
        learner.update_settings(levle="B1")
    with pytest.raises(ValueError):
        learner.update_settings(level="C2")


def test_theta_moves_the_right_way_in_bounded_steps(tmp_path):
    databases = itertools.count()

    def step(p_known, correct):
        learner = make_learner(tmp_path, name=f"{next(databases)}.sqlite")
        unit = unit_at(learner, p_known)
        before = learner.theta
        answer(learner, unit, correct, kind="warmup")
        return learner.theta - before

    assert step(0.3, True) < 0  # a hard word known: larger vocabulary than assumed
    assert step(0.9, False) > 0
    assert abs(step(0.02, True)) < abs(step(0.3, True))  # a far harder hit is probably a guess
    assert all(abs(step(p, c)) <= 0.1 for p in (0.01, 0.5, 0.99) for c in (True, False))


def test_primed_post_answers_leave_theta_alone_but_count_for_the_word(tmp_path):
    learner = make_learner(tmp_path)
    unit = unit_at(learner, 0.3)
    before = learner.theta
    answer(learner, unit, True, glossed=True)
    assert learner.theta == before
    assert 0.3 < learner.p_known(unit) < 0.7  # post answers are weak evidence


def test_theta_learns_only_from_a_first_meeting(tmp_path):
    learner = make_learner(tmp_path)
    asked, tapped = unit_at(learner, 0.5), unit_at(learner, 0.5, "esquina")
    answer(learner, asked, True, kind="warmup")
    learner.record_tap("ep1", tapped, "didnt_know")
    theta, before = learner.theta, learner.p_known(asked)
    answer(learner, asked, False, kind="warmup")
    answer(learner, tapped, True, kind="warmup")
    assert learner.theta == theta and learner.p_known(asked) < before  # the word still learns
    answer(learner, unit_at(learner, 0.5, "tejado"), False, kind="warmup")
    assert learner.theta > theta


def test_taps_are_strong_and_a_double_tap_counts_once(tmp_path):
    learner = make_learner(tmp_path)
    known_by_frequency = unit_at(learner, 0.99)
    learner.record_tap("ep1", known_by_frequency, "didnt_know")
    once = learner.p_known(known_by_frequency)
    assert once < 0.5
    learner.record_tap("ep1", known_by_frequency, "didnt_know")
    assert learner.p_known(known_by_frequency) == once
    assert learner.tapped_unknown("ep1") == {known_by_frequency.key}

    rare = unit_at(learner, 0.01, "madrugada")
    learner.record_tap("ep1", rare, "knew")
    assert learner.p_known(rare) > 0.85


def test_exposure_credit_is_tiny_capped_and_once_per_episode(tmp_path):
    learner = make_learner(tmp_path)
    unit = unit_at(learner, 0.3)
    start = learner.p_known(unit)
    learner.record_exposures("ep1", [unit])
    first = learner.p_known(unit)
    assert start < first < start + 0.05
    learner.record_exposures("ep1", [unit, unit])
    assert learner.p_known(unit) == first
    for n in range(2, 20):
        learner.record_exposures(f"ep{n}", [unit])
    logit = math.log(learner.p_known(unit) / (1 - learner.p_known(unit)))
    assert logit == pytest.approx(math.log(0.3 / 0.7) + 0.6)

    missed = unit_at(learner, 0.3, "esquina")
    learner.record_tap("ep30", missed, "didnt_know")
    before = learner.p_known(missed)
    learner.record_exposures("ep30", [missed])
    assert learner.p_known(missed) == before


def test_graduation_needs_correct_answers_on_two_days(tmp_path):
    clock = Clock()
    learner = make_learner(tmp_path, clock)
    unit = unit_at(learner, 0.2)
    answer(learner, unit, True, glossed=True)
    answer(learner, unit, True, kind="warmup")
    assert not learner.is_graduated(unit.key)
    clock.next_day()
    answer(learner, unit, True, kind="warmup", item_format="self_rating", rating="knew")
    answer(learner, unit, True, kind="placement")
    assert not learner.is_graduated(unit.key)  # neither a self rating nor placement counts
    answer(learner, unit, True, kind="warmup")
    assert learner.is_graduated(unit.key) and learner.status(unit.key) == "known"

    answer(learner, unit, False, kind="warmup")
    assert not learner.is_graduated(unit.key)
    clock.next_day()
    answer(learner, unit, True, kind="warmup")
    clock.next_day()
    answer(learner, unit, True, kind="warmup")
    assert learner.is_graduated(unit.key)
    learner.record_tap("ep9", unit, "didnt_know")
    assert not learner.is_graduated(unit.key)


def test_a_miss_is_only_made_good_on_a_later_day(tmp_path):
    clock = Clock()
    learner = make_learner(tmp_path, clock)
    unit = unit_at(learner, 0.5)
    answer(learner, unit, False)
    assert learner.is_missed(unit.key)
    answer(learner, unit, True)
    assert learner.is_missed(unit.key)
    clock.next_day()
    answer(learner, unit, True)
    assert not learner.is_missed(unit.key)


def test_stop_review_and_reset(tmp_path):
    learner = make_learner(tmp_path)
    unit = unit_at(learner, 0.1)
    learner.record_tap("ep1", unit, "stop")
    assert learner.p_known(unit) == 1.0 and learner.is_graduated(unit.key)
    learner.record_tap("ep1", unit, "review")
    assert learner.status(unit.key) == "review" and not learner.is_stopped(unit.key)
    learner.record_tap("ep1", unit, "knew")
    assert learner.status(unit.key) == "learning" and learner.p_known(unit) > 0.85
    learner.record_tap("ep1", unit, "reset")
    assert learner.p_known(unit) == pytest.approx(0.1)


def test_uncommon_sense_is_unknown_until_learned_on_its_own(tmp_path):
    learner = make_learner(tmp_path)
    bench = unit_at(learner, 0.999, "banco", gloss="bench", uncommon_sense=True)
    bank = unit_at(learner, 0.999, "banco", gloss="bank")
    assert learner.p_known(bench) < 0.2 and learner.p_known(bank) > 0.99
    theta = learner.theta
    answer(learner, bench, False, kind="warmup")
    assert learner.theta == theta  # frequency says nothing about a rare sense
    assert learner.p_known(bank) > 0.99
    learner.record_tap("ep1", bench, "knew")
    assert learner.p_known(bench) > 0.85
    learner.record_tap("ep1", bank, "stop")
    assert learner.p_known(bench) == 1.0  # "stop glossing this word" covers both


def verb(learner, p_known, word="vendrán", infinitive="venir", difficulty=0.4):
    return unit_at(
        learner, p_known, word, lemma=infinitive, pos="VERB", gloss="will come", dictionary_form=infinitive,
        form_key="Ind.Fut.irregular", form_difficulty=difficulty, morph=Morph(tense="Fut"),
    )


def test_a_miss_on_a_known_verb_counts_against_the_form(tmp_path):
    learner = make_learner(tmp_path)
    come, have = verb(learner, 0.95), verb(learner, 0.9, "tendrán", "tener")
    lemma_before, form_before = learner.p_known(come), learner.p_form_known(have)
    learner.record_tap("ep1", come, "didnt_know")
    assert learner.p_known(come) == lemma_before
    assert learner.p_form_known(have) < form_before and learner.form_missed("Ind.Fut.irregular")


def test_a_tap_after_reanalysis_is_not_mistaken_for_a_double_tap(tmp_path):
    learner = make_learner(tmp_path)
    old, new = unit_at(learner, 0.99), unit_at(learner, 0.99, "esquina")
    assert old.id == new.id
    learner.record_tap("ep1", old, "didnt_know")
    learner.record_tap("ep1", new, "didnt_know")
    assert learner.tapped_unknown("ep1") == {old.key, new.key} and learner.p_known(new) < 0.5


def test_a_miss_on_an_unknown_verb_or_an_infinitive_counts_against_the_word(tmp_path):
    learner = make_learner(tmp_path)
    rare = verb(learner, 0.4)
    learner.record_tap("ep1", rare, "didnt_know")
    assert learner.p_known(rare) < 0.2 and not learner.form_missed("Ind.Fut.irregular")

    plain = verb(learner, 0.95, "tener", "tener")
    learner.record_tap("ep1", plain, "didnt_know")
    assert learner.p_known(plain) < 0.5 and not learner.form_missed("Ind.Fut.irregular")


def test_forms_depend_on_difficulty_level_and_infinitive_answers(tmp_path):
    learner = make_learner(tmp_path)
    easy, hard = verb(learner, 0.5, difficulty=0.0), verb(learner, 0.5, difficulty=0.9)
    assert learner.p_form_known(easy) > 0.9
    assert learner.p_form_known(hard) < 0.5
    assert learner.p_form_known(unit_at(learner, 0.5)) == 1.0  # not a verb

    theta, word, before = learner.theta, learner.p_known(hard), learner.p_form_known(hard)
    answer(learner, hard, True, kind="warmup", item_format="infinitive")
    assert learner.p_form_known(hard) > before
    assert learner.theta == theta and learner.p_known(hard) == word  # tests the form only
    at_a2 = learner.p_form_known(hard)
    learner.update_settings(level="B2")
    assert learner.p_form_known(hard) > at_a2


def test_export_import_and_reopen(tmp_path):
    clock = Clock()
    learner = make_learner(tmp_path, clock)
    unit = unit_at(learner, 0.3)
    learner.update_settings(help="more", offset_ms=250)
    learner.record_tap("ep1", unit, "didnt_know")
    answer(learner, unit, True, kind="warmup")
    learner.record_exposures("ep2", [unit])
    learner.save_quiz("q1", "post", "ep1", [{"key": unit.key}])
    state = learner.export()
    assert state["settings"]["offset_ms"] == 250 and state["theta"] == learner.theta
    assert state["events"] and state["words"] and state["quizzes"] and state["contexts"]

    other = make_learner(tmp_path, clock, name="other.sqlite")
    other.import_state(state)
    assert other.export() == state and other.p_known(unit) == learner.p_known(unit)
    with pytest.raises(ValueError):
        other.import_state({**state, "schema_version": 99})
    with pytest.raises(KeyError):
        other.import_state({**state, "words": [{"key": "broken"}]})
    assert other.export() == state  # a failed import changes nothing

    learner.close()
    reopened = make_learner(tmp_path, clock)
    assert reopened.export() == state
    reopened.close()
    with sqlite3.connect(tmp_path / "learner.sqlite") as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        db.execute("PRAGMA user_version=99")
    with pytest.raises(RuntimeError):
        make_learner(tmp_path, clock)


def test_concurrent_writers_lose_nothing(tmp_path):
    learner = make_learner(tmp_path)
    unit = unit_at(learner, 0.5)
    errors = []

    def work(thread):
        try:
            for n in range(25):
                answer(learner, unit, n % 2 == 0, kind="warmup")
                learner.record_exposures(f"{thread}-{n}", [unit])
                learner.p_known(unit)
        except Exception as error:  # noqa: BLE001 - a thread cannot fail the test by itself
            errors.append(error)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert sum(e["type"] == "answer" for e in learner.export()["events"]) == 150


def simulate(tmp_path, seed, offset, answers=120):
    """A learner whose real theta is `offset` away from the level start answers adaptive questions."""
    rng = random.Random(seed)
    learner = make_learner(tmp_path, name=f"sim-{seed}-{offset}.sqlite")
    true_theta = learner.theta + offset
    for n in range(answers):
        z = learner.theta + rng.uniform(-0.6, 0.9)
        p_correct = 0.25 + 0.70 * sigmoid((z - true_theta) / SCALE)  # guesses and slips
        learner.record_answer(
            f"w{n}|NOUN", correct=rng.random() < p_correct, kind=("post", "warmup")[n % 2], z_eff=z,
            form_key=None, episode_id="e",
        )
    return learner.theta - true_theta


def test_theta_converges_on_a_simulated_learner(tmp_path):
    for offset in (-0.8, -0.4, 0.4, 0.8):
        errors = [simulate(tmp_path, seed, offset) for seed in range(6)]
        assert abs(statistics.mean(errors)) < 0.15, (offset, errors)
        assert math.sqrt(statistics.mean(e * e for e in errors)) < 0.18, (offset, errors)


def test_placement_steps_are_larger_and_shrink(tmp_path):
    learner = make_learner(tmp_path)

    def miss(n, kind):
        before = learner.theta
        learner.record_answer(
            f"p{n}|NOUN", correct=False, kind=kind, z_eff=learner.theta, form_key=None, episode_id=None
        )
        return learner.theta - before

    def misses(start, count):
        """Steps for wrong answers, each followed by a right one so theta stays in range."""
        steps = []
        for n in range(start, start + count):
            steps.append(miss(2 * n, "placement"))
            learner.record_answer(
                f"p{2 * n + 1}|NOUN", correct=True, kind="placement", z_eff=learner.theta, form_key=None,
                episode_id=None,
            )
        return steps

    quiz_step = miss(1000, "warmup")
    learner.begin_placement()
    steps = misses(0, 20)
    assert steps[0] > 2 * quiz_step and steps[-1] < 0.5 * steps[0]
    assert all(later <= earlier + 1e-9 for earlier, later in itertools.pairwise(steps))
    learner.begin_placement()
    assert misses(30, 1) == pytest.approx(steps[:1])


def test_a_snapshot_reads_state_once_and_still_sees_writes_made_inside(tmp_path):
    learner = make_learner(tmp_path)
    unit = unit_at(learner, 0.9)
    statements = []
    learner._db.set_trace_callback(statements.append)
    with learner.snapshot():
        loaded = len(statements)
        assert learner.p_known(unit) > 0.8 and not learner.is_stopped(unit.key)
        assert learner.p_form_known(unit) == 1.0 and not learner.form_missed("pret")
        assert len(statements) == loaded  # nothing was read again
        learner.record_tap("ep1", unit, "didnt_know")
        assert learner.p_known(unit) < 0.2
