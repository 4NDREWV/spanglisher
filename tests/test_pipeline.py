"""The pipeline with a stub analyzer and stub inflection, so it needs no spaCy and no lexicon."""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import threading
import time
import types
from contextlib import suppress
from pathlib import Path

import pytest

from spanglisher import subs
from spanglisher.difficulty import word_difficulty
from spanglisher.jobs import AnalysisFailed, AnalysisRequest, SubprocessRunner
from spanglisher.lexicon import FormEntry
from spanglisher.llm import (
    ClaudeProvider,
    CodexProvider,
    LLMBadOutput,
    LLMError,
    LLMNotLoggedIn,
    LLMRateLimited,
    LLMResult,
    LLMTimeout,
    LLMTransient,
    LLMUnavailable,
)
from spanglisher.models import BundleCue, Cue, EpisodeInfo, Morph, Token, Unit
from spanglisher.pipeline import analyze_episode, evolve_glossary, split_windows

FAKE = Path(__file__).with_name("fake_codex.py")
INFO = EpisodeInfo(id="ep1", title="Piloto", series="La serie", season=1, episode=1)


class StubLexicon:
    """`words` maps a lower-case surface form to the Unit fields the analyzer would give it."""

    def __init__(self, words: dict | None = None, senses: dict[str, int] | None = None):
        self.words = words or {}
        self.sense_counts = senses or {}

    def senses(self, lemma, pos=None):
        return [None] * self.sense_counts.get(lemma, 1)


class StubAnalyzer:
    """One unit per word, no phrases."""

    def __init__(self, lexicon):
        self.lexicon = lexicon

    def analyze(self, cues):
        bundle_cues, units = [], []
        for cue in cues:
            tokens = []
            for i, match in enumerate(re.finditer(r"\w+|[^\w\s]", cue.text)):
                word, is_word = match[0], match[0][0].isalnum()
                fields = dict(self.lexicon.words.get(word.lower(), {}))
                lemma = fields.pop("lemma", word.lower())
                pos = fields.pop("pos", "NOUN" if is_word else "PUNCT")
                tokens.append(Token(i=i, text=word, start=match.start(), end=match.end(), lemma=lemma,
                                    pos=pos, is_word=is_word))
                if is_word:
                    units.append(Unit(
                        id=f"{cue.id}:{i}-{i + 1}", cue_id=cue.id, token_start=i, token_end=i + 1,
                        surface=word, key=f"{lemma}|{pos}", lemma=lemma, pos=pos,
                        dictionary_form=fields.pop("dictionary_form", lemma), **fields))
            bundle_cues.append(BundleCue(id=cue.id, start_ms=cue.start_ms, end_ms=cue.end_ms, es=cue.text,
                                         tokens=tokens))
        return bundle_cues, units


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    nlp = types.ModuleType("spanglisher.nlp")
    nlp.Analyzer = StubAnalyzer
    inflect = types.ModuleType("spanglisher.inflect")
    inflect.dictionary_gloss = lambda lexicon, unit: f"dict-{unit.lemma}"
    inflect.gloss_matches_form = lambda gloss, unit: not gloss.startswith("misshapen")
    monkeypatch.setitem(sys.modules, "spanglisher.nlp", nlp)
    monkeypatch.setitem(sys.modules, "spanglisher.inflect", inflect)


def plain_reply(payload: dict) -> dict:
    return {
        "cues": [{"id": cue["id"], "en": f"English {cue['id']}"} for cue in payload["cues"]],
        "units": [{"id": unit["id"], "gloss": f"g-{unit['lemma']}",
                   "dictionary_form": unit["dictionary_form"], "uncommon_sense": False, "en_text": ""}
                  for unit in payload["units"]],
        "phrases": [],
    }


class StubProvider:
    name = "stub"
    model = "m1"

    def __init__(self, change=None):
        """`change(call_number, payload, reply)` edits the reply in place or raises."""
        self.change = change
        self.prompts: list[str] = []
        self.payloads: list[dict] = []

    def available(self):
        return True, ""

    def complete(self, prompt, schema):
        self.prompts.append(prompt)
        self.payloads.append(json.loads(prompt.split("\n")[-1]))
        reply = plain_reply(self.payloads[-1])
        if self.change:
            self.change(len(self.payloads), self.payloads[-1], reply)
        return LLMResult(reply, 100, 10)


def cues_of(*texts: str) -> list[Cue]:
    return [Cue(id=n, start_ms=n * 2000, end_ms=n * 2000 + 1500, text=text)
            for n, text in enumerate(texts, 1)]


def analyze(texts, lexicon=None, provider=None, **options):
    cues = cues_of(*texts) if isinstance(texts[0], str) else texts
    return analyze_episode(cues, INFO, lexicon or StubLexicon(), provider, **options)


def test_claude_translates_an_episode(tmp_path, monkeypatch):
    monkeypatch.delenv("FAKE_CLAUDE_MODE", raising=False)
    monkeypatch.delenv("FAKE_CLAUDE_AUTH", raising=False)
    provider = ClaudeProvider(str(FAKE.with_name("fake_claude.py")), config_dir=tmp_path / "claude")
    bundle = analyze(["Vendrán."], provider=provider)
    assert bundle.analysis.provider == "claude" and bundle.analysis.windows_failed == 0
    assert bundle.cues[0].en and bundle.units[0].gloss_source == "llm"


def set_unit(unit_id, **changes):
    def change(_call, _payload, reply):
        next(unit for unit in reply["units"] if unit["id"] == unit_id).update(changes)
    return change


def by_surface(bundle, surface):
    return [unit for unit in bundle.units if unit.surface == surface]


# Windows


def timed(count, *, pauses=(), texts=None):
    cues, clock = [], 0
    for index in range(count):
        clock += 6000 if index - 1 in pauses else 200
        text = (texts or {}).get(index, "Vale.")
        cues.append(BundleCue(id=index + 1, start_ms=clock, end_ms=clock + 1000, es=text))
        clock += 1000
    return cues


def sizes(cues):
    windows = split_windows(cues)
    assert [i for window in windows for i in window] == list(range(len(cues)))
    return [len(window) for window in windows]


def test_windows_aim_at_forty_cues():
    assert sizes(timed(100)) == [40, 40, 20]
    assert sizes(timed(90)) == [40, 50]  # a short rest is not worth a call of its own
    assert sizes([]) == []


def test_windows_do_not_split_a_sentence():
    assert sizes(timed(90, texts={39: "Y entonces,"})) == [41, 49]
    assert sizes(timed(90, texts={39: "Y entonces...", 40: "...se fue."})) == [41, 49]
    assert sizes(timed(90, texts={39: "Bueno...", 40: "Adiós."})) == [40, 50]


def test_windows_break_at_pauses_once_long_enough():
    assert sizes(timed(70, pauses={24})) == [25, 45]
    assert sizes(timed(60, pauses={4})) == [40, 20]


def test_an_endless_sentence_is_still_cut():
    assert sizes(timed(130, texts=dict.fromkeys(range(130), "y"))) == [40, 40, 50]


def test_context_cues_surround_each_window():
    provider = StubProvider()

    analyze([f"Frase {n}." for n in range(1, 91)], provider=provider)

    first, second = provider.payloads
    assert first["context_before"] == []
    assert [cue["id"] for cue in first["context_after"]] == [41, 42, 43, 44]
    assert [cue["id"] for cue in second["context_before"]] == [37, 38, 39, 40]
    assert second["context_after"] == []
    assert first["show"] == {"title": "Piloto", "series": "La serie", "season": 1, "episode": 1}


# What is sent


def test_sends_candidates_hard_verbs_and_a_few_words_with_many_senses():
    many = [f"w{n}" for n in range(12)]
    words = {
        "vendrán": {"lemma": "venir", "pos": "VERB"},
        "gracias": {"skip_reason": "intj"},
        "estuvo": {"lemma": "estar", "pos": "VERB", "skip_reason": "frequent", "form_difficulty": 0.8},
        "está": {"lemma": "estar", "pos": "VERB", "skip_reason": "frequent", "form_difficulty": 0.1},
        "casa": {"skip_reason": "frequent"},
        **{word: {"skip_reason": "frequent"} for word in many},
    }
    senses = {"casa": 2} | {word: 5 + n for n, word in enumerate(many)}
    provider = StubProvider()

    bundle = analyze(["Vendrán, gracias.", "Estuvo, está, casa.", " ".join(many)],
                     StubLexicon(words, senses), provider)

    assert [unit["es"] for unit in provider.payloads[0]["units"]] == ["Vendrán", "Estuvo", *many[4:]]
    assert by_surface(bundle, "casa")[0].gloss_source == "dictionary"  # not sent
    assert by_surface(bundle, "gracias")[0].gloss == ""


@pytest.mark.parametrize("provider", [None, StubProvider()], ids=["dictionary", "llm"])
def test_words_skipped_as_probably_known_still_get_a_dictionary_gloss(provider):
    lexicon = StubLexicon({
        "casa": {"skip_reason": "frequent"}, "hotel": {"skip_reason": "cognate"},
        "la": {"pos": "DET", "skip_reason": "function"}, "gracias": {"skip_reason": "intj"},
    })

    bundle = analyze(["La casa, hotel, gracias."], lexicon, provider)

    assert [(u.surface, u.gloss, u.gloss_source, u.skip_reason) for u in bundle.units] == [
        ("La", "", "none", "function"), ("casa", "dict-casa", "dictionary", "frequent"),
        ("hotel", "dict-hotel", "dictionary", "cognate"), ("gracias", "", "none", "intj"),
    ]


def test_english_subtitles_are_matched_by_time():
    english = [Cue(id=90, start_ms=2100, end_ms=3400, text="Hello\nthere"),
               Cue(id=91, start_ms=5900, end_ms=6150, text="barely touches")]
    provider = StubProvider()

    analyze(["Hola.", "Adiós."], provider=provider, english_context=english,
            series_glossary={"Sintel": "Sintel"})

    payload = provider.payloads[0]
    assert payload["cues"][0]["english_subtitle"] == "Hello there"
    assert "english_subtitle" not in payload["cues"][1]
    assert payload["glossary"] == {"Sintel": "Sintel"}


# Checking the reply


def test_accepted_reply_fills_english_and_glosses():
    provider = StubProvider(set_unit("1:0-1", gloss='"[will come]"', en_text="will come"))

    def english(call, payload, reply):
        provider_change(call, payload, reply)
        reply["cues"][0]["en"] = "They  will come\ntomorrow."

    provider_change, provider.change = provider.change, english
    progress = []

    bundle = analyze(["Vendrán mañana."], provider=provider,
                     progress=lambda done, total: progress.append((done, total)))

    unit = by_surface(bundle, "Vendrán")[0]
    assert bundle.cues[0].en == "They will come tomorrow."
    assert (unit.gloss, unit.gloss_source) == ("will come", "llm")
    assert bundle.cues[0].en[slice(*unit.en_span)] == "will come"
    info = bundle.analysis
    assert (info.provider, info.windows_total, info.windows_failed) == ("stub", 1, 0)
    assert (info.input_tokens, info.output_tokens) == (100, 10)
    assert progress == [(1, 1)]


@pytest.mark.parametrize("gloss", ["one two three four", "misshapen", "[]", None])
def test_a_bad_gloss_falls_back_to_the_dictionary(gloss):
    provider = StubProvider(set_unit("1:0-1", gloss=gloss, uncommon_sense=True))

    bundle = analyze(["Paquetes rotos."], provider=provider)

    bad, good = bundle.units
    assert (bad.gloss, bad.gloss_source, bad.uncommon_sense) == ("dict-paquetes", "dictionary", False)
    assert (good.gloss, good.gloss_source) == ("g-rotos", "llm")
    assert any("rejected" in warning for warning in bundle.analysis.warnings)


def test_a_unit_missing_from_the_reply_falls_back_to_the_dictionary():
    def drop(_call, _payload, reply):
        reply["units"] = [{"id": "9:9-9", "gloss": "ghost"}]

    bundle = analyze(["Hola."], provider=StubProvider(drop))

    assert bundle.units[0].gloss == "dict-hola"
    assert any("unknown unit ids: 9:9-9" in warning for warning in bundle.analysis.warnings)


@pytest.mark.parametrize(("proposed", "expected"), [("Darse", "darse"), ("dar", "dar"), ("entregar", "dar")])
def test_dictionary_form_of_a_verb_must_match_its_lemma(proposed, expected):
    lexicon = StubLexicon({"dio": {"lemma": "dar", "pos": "VERB"}})
    provider = StubProvider(set_unit("1:0-1", dictionary_form=proposed))

    bundle = analyze(["Dio."], lexicon, provider)

    assert bundle.units[0].dictionary_form == expected
    assert bool(bundle.analysis.warnings) == (proposed == "entregar")


def test_english_spans_are_whole_words_near_the_unit():
    def spans(_call, _payload, reply):
        reply["cues"][0]["en"] = "The box, the boxer's lid, the box's lid and a box."
        first, second, third, fourth = reply["units"]
        first["en_text"] = fourth["en_text"] = "box"
        second["en_text"] = "oxe"  # only inside a word
        third["en_text"] = "LID"  # other case

    bundle = analyze(["Caja otra mal caja."], provider=StubProvider(spans))

    english = bundle.cues[0].en
    first, second, third, fourth = [unit.en_span for unit in bundle.units]
    assert first == (4, 7)
    assert fourth == (english.rindex("box"), english.rindex("box") + 3)
    assert second is None
    assert english[slice(*third)] == "lid"
    assert bundle.units[1].gloss == "g-otra"  # a lost link keeps the gloss


def test_uncommon_sense_makes_a_skipped_word_a_candidate():
    lexicon = StubLexicon({"banco": {"skip_reason": "frequent"}}, {"banco": 9})
    provider = StubProvider(set_unit("1:0-1", uncommon_sense=True))

    bundle = analyze(["Banco."], lexicon, provider)

    assert bundle.units[0].uncommon_sense and bundle.units[0].skip_reason is None


# Phrases

PHRASE_WORDS = {
    "se": {"pos": "PRON", "skip_reason": "function", "zipf": 7.0, "z_eff": 7.5},
    "dio": {"lemma": "dar", "pos": "VERB", "zipf": 6.0, "z_eff": 6.0, "difficulty": 0.2,
            "morph": Morph(mood="Ind", tense="Past", person=3, number="Sing"),
            "form_key": "Ind.Past.irregular", "form_difficulty": 0.6},
    "cuenta": {"zipf": 5.0, "z_eff": 5.0, "difficulty": 0.4},
}


def phrases(*entries):
    def change(_call, _payload, reply):
        reply["cues"][0]["en"] = "He realized it."
        reply["phrases"] = [
            {"cue_id": 1, "es_text": text, "gloss": "realized", "dictionary_form": "Darse cuenta",
             "en_text": "realized"} for text in entries]
    return change


def test_an_idiom_replaces_the_word_units_it_covers():
    bundle = analyze(["Se dio\ncuenta, sí.", "Darse cuenta."], StubLexicon(PHRASE_WORDS),
                     StubProvider(phrases("Se dio cuenta.")))

    phrase = bundle.units[0]
    assert [unit.surface for unit in bundle.units[:2]] == ["Se dio\ncuenta", "sí"]
    assert (phrase.id, phrase.kind, phrase.key) == ("1:0-3", "phrase", "phrase:darse cuenta")
    assert (phrase.pos, phrase.dictionary_form, phrase.gloss) == ("VERB", "darse cuenta", "realized")
    assert (phrase.morph.tense, phrase.form_key, phrase.form_difficulty) == ("Past", "Ind.Past.irregular", 0.6)
    assert phrase.zipf == phrase.z_eff == pytest.approx(3.8)  # "cuenta" at 5.0, less the idiom penalty
    assert phrase.difficulty == word_difficulty(phrase.z_eff)
    assert bundle.cues[0].en[slice(*phrase.en_span)] == "realized"
    assert phrase.skip_reason is None


def test_an_idiom_of_very_common_words_is_still_harder_than_they_are():
    words = {"por": {"pos": "ADP", "zipf": 7.2}, "lo": {"pos": "PRON", "zipf": 7.0},
             "menos": {"pos": "ADV", "zipf": 6.0}}

    bundle = analyze(["Por lo menos."], StubLexicon(words), StubProvider(phrases("Por lo menos")))

    phrase = bundle.units[0]
    assert phrase.zipf == phrase.z_eff == pytest.approx(4.5)
    assert phrase.difficulty == word_difficulty(4.5) > 0


def test_recurrence_is_counted_after_phrases_replace_words():
    def both(call, payload, reply):
        phrases("Se dio cuenta")(call, payload, reply)
        reply["phrases"].append(dict(reply["phrases"][0], cue_id=2))

    bundle = analyze(["Se dio cuenta.", "Se dio cuenta.", "Cuenta."], StubLexicon(PHRASE_WORDS),
                     StubProvider(both))

    assert [(unit.key, unit.recurrence) for unit in bundle.units] == [
        ("phrase:darse cuenta", 2), ("phrase:darse cuenta", 2), ("cuenta|NOUN", 1)]


@pytest.mark.parametrize("text", ["io cuenta", "Se dio cuent", "se enteró", "cuenta", ""])
def test_an_idiom_that_is_not_whole_words_of_the_cue_is_dropped(text):
    bundle = analyze(["Se dio cuenta."], StubLexicon(PHRASE_WORDS), StubProvider(phrases(text)))

    assert [unit.surface for unit in bundle.units] == ["Se", "dio", "cuenta"]
    assert any("dropped" in warning for warning in bundle.analysis.warnings)


def test_a_second_idiom_never_overlaps_a_phrase():
    bundle = analyze(["Se dio cuenta."], StubLexicon(PHRASE_WORDS),
                     StubProvider(phrases("dio cuenta", "Se dio")))

    assert [unit.surface for unit in bundle.units] == ["Se", "dio cuenta"]


# Failures


def drop_last_cue(*calls):
    def change(call, _payload, reply):
        if call in calls:
            del reply["cues"][-1]
    return change


def test_an_invalid_window_is_retried_with_its_faults_listed():
    provider = StubProvider(drop_last_cue(1))

    bundle = analyze(["Uno.", "Dos."], provider=provider)

    assert "cue 2 is missing" not in provider.prompts[0]
    assert "cue 2 is missing" in provider.prompts[1]
    assert [cue.en for cue in bundle.cues] == ["English 1", "English 2"]
    assert bundle.analysis.windows_failed == 0
    assert bundle.analysis.input_tokens == 200


def test_a_window_that_stays_invalid_uses_the_dictionary():
    provider = StubProvider(drop_last_cue(1, 2))

    bundle = analyze(["Uno.", "Dos."], provider=provider)

    assert len(provider.prompts) == 2
    assert bundle.analysis.windows_failed == 1
    assert [cue.en for cue in bundle.cues] == ["", ""]
    assert {unit.gloss_source for unit in bundle.units} == {"dictionary"}


def duplicate_cue(_call, _payload, reply):
    reply["cues"].append(dict(reply["cues"][0]))


def blank_english(_call, _payload, reply):
    reply["cues"][0]["en"] = "  "


def no_cues(_call, _payload, reply):
    reply.clear()


@pytest.mark.parametrize("change", [duplicate_cue, blank_english, no_cues])
def test_other_invalid_cue_lists(change):
    bundle = analyze(["Uno."], provider=StubProvider(change))

    assert bundle.analysis.windows_failed == 1 and bundle.cues[0].en == ""


@pytest.mark.parametrize(("error", "calls"), [(LLMBadOutput("broken"), 2), (LLMTimeout("slow"), 1)])
def test_only_bad_output_is_asked_for_again(error, calls):
    def fail(_call, _payload, _reply):
        raise error

    provider = StubProvider(fail)

    bundle = analyze(["Uno."], provider=provider)

    assert len(provider.prompts) == calls
    assert bundle.analysis.windows_failed == 1
    assert bundle.units[0].gloss == "dict-uno"


@pytest.mark.parametrize("error", [LLMRateLimited("limit"), LLMNotLoggedIn("login")])
def test_an_interrupted_episode_resumes_without_paying_again(error, tmp_path):
    texts = [f"Frase {n}." for n in range(1, 91)]
    cache = tmp_path / "work" / "cache"

    def stop_at_second(call, _payload, _reply):
        if call == 2:
            raise error

    with pytest.raises(type(error)) as raised:
        analyze(texts, provider=StubProvider(stop_at_second), cache_dir=cache)

    assert raised.value.windows_total == 2
    assert [window["window"] for window in raised.value.completed_windows] == [0]
    assert len(list(cache.iterdir())) == 1

    provider = StubProvider()
    bundle = analyze(texts, provider=provider, cache_dir=cache)

    assert len(provider.prompts) == 1 and provider.payloads[0]["cues"][0]["id"] == 41
    assert all(cue.en == f"English {cue.id}" for cue in bundle.cues)
    assert bundle.analysis.input_tokens == 200


def test_the_cache_follows_model_and_inputs_and_survives_damage(tmp_path):
    def run(texts, model="m1"):
        provider = StubProvider()
        provider.model = model
        analyze(texts, provider=provider, cache_dir=tmp_path)
        return len(provider.prompts)

    assert [run(["Uno."]), run(["Uno."]), run(["Uno."], "m2"), run(["Dos."])] == [1, 0, 1, 1]
    for path in tmp_path.iterdir():
        path.write_text("{half")
    assert run(["Uno."]) == 1


def test_a_failed_window_is_not_cached(tmp_path):
    analyze(["Uno.", "Dos."], provider=StubProvider(drop_last_cue(1, 2)), cache_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []


def failing(errors: dict):
    """Raise on the given call numbers."""
    def change(call, _payload, _reply):
        if call in errors:
            raise errors[call]
    return change


FOUR_WINDOWS = [f"Frase {n}." for n in range(1, 171)]


@pytest.mark.parametrize("error", [LLMTimeout("slow"), LLMTransient("no network"), LLMError("bad model")])
def test_two_provider_failures_in_a_row_stop_the_episode(error, tmp_path):
    provider = StubProvider(failing({2: error, 3: error}))

    with pytest.raises(LLMUnavailable) as raised:
        analyze(FOUR_WINDOWS, provider=provider, cache_dir=tmp_path)

    stopped = raised.value
    assert len(provider.prompts) == 3  # the fourth window is never asked for
    assert stopped.retryable and stopped.__cause__ is error and str(error) in str(stopped)
    assert stopped.windows_total == 4
    assert [window["window"] for window in stopped.completed_windows] == [0]

    again = StubProvider()
    bundle = analyze(FOUR_WINDOWS, provider=again, cache_dir=tmp_path)

    assert len(again.prompts) == 3 and bundle.analysis.windows_failed == 0
    assert all(cue.en for cue in bundle.cues)


@pytest.mark.parametrize(("errors", "failed"), [
    ({1: LLMTimeout("a"), 3: LLMTimeout("b")}, 2),  # not in a row
    ({n: LLMBadOutput("broken") for n in range(1, 5)}, 2),  # two windows, but the provider answers
    ({1: LLMTimeout("a"), 2: LLMBadOutput("b"), 3: LLMBadOutput("b"), 4: LLMTimeout("c")}, 3),
])
def test_other_failures_only_degrade_their_own_window(errors, failed):
    bundle = analyze(FOUR_WINDOWS, provider=StubProvider(failing(errors)))

    assert bundle.analysis.windows_failed == failed
    assert bundle.cues[-1].en


def test_a_cached_window_separates_two_failures(tmp_path):
    """Otherwise two windows that always fail would stop every retry, with finished ones between them."""
    first = StubProvider(failing({1: LLMTimeout("a"), 3: LLMRateLimited("limit")}))
    with pytest.raises(LLMRateLimited):
        analyze(FOUR_WINDOWS, provider=first, cache_dir=tmp_path)

    again = StubProvider(failing({1: LLMTimeout("a"), 2: LLMTimeout("c")}))
    bundle = analyze(FOUR_WINDOWS, provider=again, cache_dir=tmp_path)

    assert len(again.prompts) == 3  # window 2 came from the cache
    assert bundle.analysis.windows_failed == 2


# Several windows at once


class ParallelStub(StubProvider):
    """Calls come from several threads in no fixed order, so `act` is told which window it has."""

    def __init__(self, act=None, parallel=4):
        super().__init__()
        self.act = act
        self.parallel = parallel
        self.asked: list[int] = []
        self.stopped = threading.Event()
        self.killed = False

    def complete(self, prompt, schema):
        payload = json.loads(prompt.split("\n")[-1])
        window = payload["cues"][0]["id"] // 40
        self.asked.append(window)
        reply = plain_reply(payload)
        if self.act:
            self.act(window, payload, reply)
        return LLMResult(reply, 100, 10)

    def stop(self, *, kill=False):
        self.killed = self.killed or kill
        self.stopped.set()


def windows_of(count: int) -> list[str]:
    return [f"Frase {n}." for n in range(1, 40 * count + 1)]


def test_replies_in_any_order_give_the_bundle_of_a_sequential_run():
    def faults(window, payload, reply):  # something to warn about in every window, and one that fails
        reply["units"][0]["gloss"] = "misshapen"
        reply["units"].append({"id": f"9:{window}", "gloss": "ghost"})
        reply["phrases"] = [{"cue_id": payload["cues"][0]["id"], "es_text": f"nada {window}", "gloss": "x"}]
        if window == 2:
            reply["cues"].clear()

    def run(provider):
        progress = []
        bundle = analyze(windows_of(5), provider=provider, progress=lambda *step: progress.append(step))
        return bundle.model_dump(exclude={"analysis": {"created_at", "seconds"}}), progress

    answered = [threading.Event() for _ in range(5)]
    order: list[int] = []

    def last_first(window, payload, reply):
        if 0 < window < 4:
            assert answered[window + 1].wait(5)
        faults(window, payload, reply)
        order.append(window)
        answered[window].set()

    expected = run(ParallelStub(faults, parallel=1))

    assert run(ParallelStub(last_first)) == expected
    assert list(dict.fromkeys(order)) == [0, 4, 3, 2, 1]


def test_calls_are_made_one_at_a_time_until_one_is_answered(tmp_path):
    def limit(window, *_):
        if window == 1:
            raise LLMRateLimited("limit")

    with pytest.raises(LLMRateLimited):  # leaves window 0 in the cache
        analyze(windows_of(6), provider=ParallelStub(limit, parallel=1), cache_dir=tmp_path)
    others = threading.Event()
    together = threading.Barrier(3, timeout=5)

    def act(window, *_):
        if window < 3:
            assert not others.wait(0.3)  # nothing else is under way
            if window == 1:
                raise LLMTimeout("slow")
        else:
            others.set()
            together.wait()

    provider = ParallelStub(act)
    bundle = analyze(windows_of(6), provider=provider, cache_dir=tmp_path)

    assert provider.asked[:2] == [1, 2] and sorted(provider.asked[2:]) == [3, 4, 5]
    assert bundle.analysis.windows_failed == 1


def test_a_usage_limit_mid_run_keeps_what_was_under_way(tmp_path):
    def act(window, *_):
        if window == 2:
            raise LLMRateLimited("limit")
        if window in (1, 3):
            assert provider.stopped.wait(5)  # answered after the limit was seen

    provider = ParallelStub(act, parallel=3)
    with pytest.raises(LLMRateLimited) as raised:
        analyze(windows_of(6), provider=provider, cache_dir=tmp_path)

    assert sorted(provider.asked) == [0, 1, 2, 3] and not provider.killed
    assert [window["window"] for window in raised.value.completed_windows] == [0, 1, 3]
    assert raised.value.windows_total == 6 and len(list(tmp_path.iterdir())) == 3

    again = ParallelStub()
    bundle = analyze(windows_of(6), provider=again, cache_dir=tmp_path)

    assert sorted(again.asked) == [2, 4, 5]
    assert all(cue.en == f"English {cue.id}" for cue in bundle.cues)


def test_failures_of_neighbouring_windows_stop_a_parallel_run(tmp_path):
    def act(window, *_):
        if window in (2, 3):
            raise LLMTimeout("slow")
        if window:
            assert provider.stopped.wait(5)

    provider = ParallelStub(act)
    with pytest.raises(LLMUnavailable, match="stub failed on 2 windows in a row: slow") as raised:
        analyze(windows_of(5), provider=provider, cache_dir=tmp_path)

    assert [window["window"] for window in raised.value.completed_windows] == [0, 1, 4]


def test_a_usage_limit_seen_after_an_outage_is_the_one_reported():
    def act(window, *_):
        if window in (2, 3):
            raise LLMTimeout("slow")
        if window == 4:
            assert provider.stopped.wait(5)
            raise LLMRateLimited("limit")

    provider = ParallelStub(act)
    with pytest.raises(LLMRateLimited):
        analyze(windows_of(5), provider=provider)


def test_failures_apart_do_not_stop_a_parallel_run():
    def act(window, *_):
        if window in (1, 3):
            raise LLMTimeout("slow")

    bundle = analyze(windows_of(5), provider=ParallelStub(act))

    assert bundle.analysis.windows_failed == 2


@pytest.mark.parametrize("where", ["in a call", "in the caller"])
def test_an_unexpected_error_ends_the_running_calls(where):
    def act(window, *_):
        if window == 2 and where == "in a call":
            raise KeyboardInterrupt
        if window > 1:
            assert provider.stopped.wait(5)

    def progress(done, _total):
        if done == 2 and where == "in the caller":
            raise KeyboardInterrupt

    provider = ParallelStub(act)
    with pytest.raises(KeyboardInterrupt):
        analyze(windows_of(5), provider=provider, progress=progress)

    assert provider.killed


def test_without_a_provider_everything_comes_from_the_dictionary():
    lexicon = StubLexicon({"la": {"pos": "DET", "skip_reason": "function"}})
    progress = []

    bundle = analyze(["La caja."], lexicon, None,
                     progress=lambda done, total: progress.append((done, total)))

    assert (bundle.analysis.provider, bundle.analysis.windows_total) == ("dictionary", 0)
    assert bundle.cues[0].en == ""
    assert [(u.gloss, u.gloss_source) for u in bundle.units] == [("", "none"), ("dict-caja", "dictionary")]
    assert progress == [(1, 1)]


# With the real provider and the fake CLI


@pytest.fixture
def codex(tmp_path, monkeypatch):
    for name in ("FAKE_CODEX_MODE", "FAKE_CODEX_LOG", "FAKE_CODEX_DELAY", "SPANGLISHER_CODEX_MODEL",
                 "SPANGLISHER_CODEX_PARALLEL"):
        monkeypatch.delenv(name, raising=False)
    return CodexProvider(str(FAKE), codex_home=tmp_path / "home", sleep=lambda _: None)


def test_end_to_end_with_the_fake_cli(codex):
    lexicon = StubLexicon({"vendrán": {"lemma": "venir", "pos": "VERB", "morph": Morph(tense="Fut")}})

    bundle = analyze(["Vendrán paquetes."], lexicon, codex)

    assert bundle.analysis.provider == "codex" and bundle.analysis.windows_failed == 0
    assert bundle.cues[0].en.startswith("EN: will ")
    for unit in bundle.units:
        assert unit.gloss_source == "llm"
        assert bundle.cues[0].en[slice(*unit.en_span)] == unit.gloss


@pytest.mark.parametrize("mode", ["bad_json", "bad_schema", "missing_cue", "transient"])
def test_bad_cli_output_degrades_to_the_dictionary(codex, monkeypatch, mode):
    monkeypatch.setenv("FAKE_CODEX_MODE", mode)

    bundle = analyze(["Uno.", "Dos."], provider=codex)

    assert bundle.analysis.windows_failed == 1
    assert {unit.gloss_source for unit in bundle.units} == {"dictionary"}


def test_a_dead_connection_stops_the_episode(codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "transient")

    with pytest.raises(LLMUnavailable, match="codex failed on 2 windows in a row: stream disconnected"):
        analyze([f"Frase {n}." for n in range(1, 91)], provider=codex)


def test_a_usage_limit_from_the_cli_stops_the_episode(codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "rate_limit")

    with pytest.raises(LLMRateLimited):
        analyze(["Uno."], provider=codex)


# The analysis child of the service, with stubs for the language parts
CHILD = f"""
import sys, types
from pathlib import Path
sys.path.insert(0, {str(FAKE.parent.parent)!r})
from tests import test_pipeline as stubs
nlp, inflect, lexicon = (types.ModuleType(f"spanglisher.{{name}}") for name in ("nlp", "inflect", "lexicon"))
nlp.Analyzer = stubs.StubAnalyzer
inflect.dictionary_gloss = lambda lexicon, unit: ""
inflect.gloss_matches_form = lambda gloss, unit: True
lexicon.Lexicon = lambda path: stubs.StubLexicon()
sys.modules.update({{module.__name__: module for module in (nlp, inflect, lexicon)}})
from spanglisher.jobs import analyze_child
sys.exit(analyze_child(Path(sys.argv[1])))
"""


def living(group: int) -> list[int]:
    """The processes of a process group that have not ended."""
    found = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with suppress(OSError):
            state, _parent, pgrp = stat.read_text().rsplit(")", 1)[1].split()[:3]
            if int(pgrp) == group and state != "Z":
                found.append(int(stat.parent.name))
    return found


@pytest.mark.parametrize("how", ["stop", "kill"])
def test_a_parallel_analysis_that_ends_early_leaves_no_codex(tmp_path, monkeypatch, how):
    log = tmp_path / "log.jsonl"
    for name, value in (("FAKE_CODEX_MODE", "hang_rest"), ("FAKE_CODEX_LOG", log), ("CODEX_HOME", tmp_path),
                        ("SPANGLISHER_CODEX_BIN", FAKE), ("SPANGLISHER_CODEX_PARALLEL", 3)):
        monkeypatch.setenv(name, str(value))
    subtitle = tmp_path / "ep.es.srt"
    subtitle.write_text(subs.to_srt(cues_of(*FOUR_WINDOWS)), encoding="utf-8")
    request = AnalysisRequest(episode=INFO, subtitle_path=str(subtitle), lexicon_path="unused",
                              work_dir=str(tmp_path), provider="codex", output_path=str(tmp_path / "b.json"))
    runner = SubprocessRunner([sys.executable, "-c", CHILD], timeout_s=60)
    failures: list[str] = []

    def run():
        with pytest.raises(AnalysisFailed) as failure:
            runner(request, lambda *_: None)
        failures.append(failure.value.message)

    def hanging() -> list[int]:
        """The pid of each Codex run after the first, which is also its process group."""
        lines = log.read_text().split("\n")[:-1] if log.exists() else []
        return [record["pid"] for record in map(json.loads, lines) if record["command"] == "exec"][1:]

    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.monotonic() + 30
    while len(hanging()) < 3 and time.monotonic() < deadline:
        time.sleep(0.05)
    groups = hanging()
    try:
        assert len(groups) == 3
        if how == "stop":
            runner.stop()  # SIGTERM, as when the service stops
        else:
            os.killpg(runner._process.pid, signal.SIGKILL)  # as when memory runs out
        thread.join(8)
        assert not thread.is_alive()
        assert how == "kill" or "exit 143" in failures[0]  # it left on its own, not by SIGKILL
        deadline = time.monotonic() + 5
        # stop ends each whole group; after a kill the kernel only signals Codex itself
        left = (lambda: [p for g in groups for p in living(g) if how == "stop" or p == g])
        while left() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert left() == []
    finally:
        runner.stop()
        for group in groups:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


# Series glossary


def test_glossary_keeps_names_and_recurring_terms():
    words = {
        "scales": {"pos": "PROPN", "skip_reason": "propn"},
        "gracias": {"pos": "PROPN", "skip_reason": "propn"},  # a tagger mistake at the start of a line
        "vino": {"lemma": "venir", "pos": "VERB"},
    }
    bundle = analyze(["Ven, Scales.", "Gracias. Vino dragón.", "Vino dragón, cueva."], StubLexicon(words),
                     StubProvider())

    glossary = evolve_glossary(bundle, {"cueva": "lair", "dragón": "dragon", "antigua": "old"})

    assert list(glossary.items()) == [
        ("Scales", "Scales"), ("dragón", "dragon"), ("cueva", "lair"), ("antigua", "old")]


def test_glossary_takes_no_dictionary_glosses_and_stays_bounded():
    bundle = analyze(["Ven, Sintel. Dragón, dragón."], StubLexicon(
        {"sintel": {"pos": "PROPN", "skip_reason": "propn"}}))
    old = {f"t{n}": str(n) for n in range(200)}

    glossary = evolve_glossary(bundle, old)

    assert len(glossary) == 80 and next(iter(glossary)) == "Sintel" and "dragón" not in glossary
    assert len(old) == 200


@pytest.mark.parametrize("person, adopted", [(1, True), (3, False)])
def test_a_gloss_in_the_other_tense_of_an_ambiguous_form_corrects_the_reading(person, adopted):
    """"lanzamos" is present or past. Only a reading with the same person and number may be adopted."""
    present = Morph(verb_form="Fin", mood="Ind", tense="Pres", person=1, number="Plur")
    past = Morph(verb_form="Fin", mood="Ind", tense="Past", person=person, number="Plur")
    lexicon = StubLexicon({"lanzamos": {"lemma": "lanzar", "pos": "VERB", "morph": present,
                                        "form_key": "Ind.Pres.regular"}})
    lexicon.forms = lambda form: [FormEntry(form, "lanzar", "VERB", morph, False, False)
                                  for morph in (present, past)]
    lexicon.zipf = lexicon.lemma_zipf = lambda *_: 4.0
    sys.modules["spanglisher.inflect"].gloss_matches_form = (
        lambda gloss, unit: gloss.endswith("ed") == (unit.morph.tense == "Past"))
    provider = StubProvider(set_unit("1:0-1", gloss="we launched"))
    unit = by_surface(analyze(["lanzamos"], lexicon, provider), "lanzamos")[0]
    if adopted:
        assert (unit.gloss, unit.gloss_source, unit.form_key) == ("we launched", "llm", "Ind.Past.regular")
        assert unit.morph == past
    else:
        assert (unit.gloss, unit.gloss_source, unit.morph) == ("dict-lanzar", "dictionary", present)
