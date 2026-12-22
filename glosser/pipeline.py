"""Cues to episode bundle: analysis, one LLM call per scene window, then validation.

The LLM reply is checked, never trusted: whatever fails a check falls back to the dictionary.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .difficulty import form_difficulty, form_key, phrase_zipf, word_difficulty
from .llm import (
    GlossProvider,
    LLMBadOutput,
    LLMError,
    LLMNotLoggedIn,
    LLMRateLimited,
    LLMUnavailable,
)
from .models import AnalysisInfo, Bundle, BundleCue, Cue, EpisodeInfo, Morph, Unit
from .prompts import PROMPT_VERSION, WINDOW_SCHEMA, window_prompt

GAP_MS = 4000
TARGET_CUES = 40
MAX_CUES = 60
MIN_CUES = 20  # a pause ends a window only once it is this long, so that short scenes share a call
CONTEXT_CUES = 4
HARD_FORM = 0.4  # form_difficulty from which a frequent verb is still sent; decide.py hints from here too
MANY_SENSES = 5
MAX_SENSE_CHECKS = 8  # frequent words per window that are sent to be checked for an uncommon sense
# Skipped only as probably known: the viewer can say otherwise (decide.py), so they need a gloss too.
PRESUMED_KNOWN = ("frequent", "cognate")
GLOSSARY_MAX = 80
MAX_WARNINGS = 100
MAX_FAILURES_IN_A_ROW = 2  # windows the provider did not answer, before the episode is stopped
VERB_POS = ("VERB", "AUX")
_EDGE_PUNCTUATION = " ¿?¡!.,;:…\"'«»“”()[]-—"


def analyze_episode(
    cues: list[Cue],
    info: EpisodeInfo,
    lexicon,
    provider: GlossProvider | None,
    *,
    series_glossary: dict[str, str] | None = None,
    english_context: list[Cue] | None = None,
    progress: Callable[[int, int], None] | None = None,
    cache_dir: Path | None = None,
) -> Bundle:
    """Without a provider every gloss comes from the dictionary and `en` stays empty.

    LLMRateLimited, LLMNotLoggedIn and LLMUnavailable (the provider failed on two windows in a row)
    stop the episode; they carry `completed_windows`. With a `cache_dir`, finished windows are kept
    there and a later run does not ask for them again. Up to `provider.parallel` windows are asked for
    at once; the replies are applied in window order, in the calling thread.
    """
    from .nlp import Analyzer  # spaCy is heavy

    started = time.monotonic()
    bundle_cues, analyzed = Analyzer(lexicon).analyze(cues)
    units_of: dict[int, list[Unit]] = {cue.id: [] for cue in bundle_cues}
    for unit in analyzed:
        units_of[unit.cue_id].append(unit)

    windows = split_windows(bundle_cues) if provider else []
    english = _match_english(bundle_cues, english_context or [])
    warnings: list[str] = []
    failed = input_tokens = output_tokens = 0
    if provider is None:
        for unit in _select(analyzed, lexicon):
            _use_dictionary(unit, lexicon)

    # All prompts are made here, before any reply changes a unit.
    prepared: list[tuple[dict[int, BundleCue], list[Unit]]] = []
    payloads: list[dict] = []
    for window in windows:
        here = {bundle_cues[i].id: bundle_cues[i] for i in window}
        sent = _select([unit for cue_id in here for unit in units_of[cue_id]], lexicon)
        prepared.append((here, sent))
        payloads.append(_payload(bundle_cues, window, sent, info, series_glossary, english))

    with closing(_replies(provider, payloads, cache_dir)) as replies:
        for number, reply in enumerate(replies):
            here, sent = prepared[number]
            input_tokens += reply.input_tokens
            output_tokens += reply.output_tokens
            if reply.data is None:
                failed += 1
                warnings.append(f"window {number + 1} of {len(windows)} used the dictionary: "
                                + "; ".join(reply.problems[:3]))
                for unit in sent:
                    _use_dictionary(unit, lexicon)
            else:
                for cue_id, cue in here.items():
                    cue.en = reply.english[cue_id]
                _apply_units(reply.data, sent, here, lexicon, warnings)
                _apply_phrases(reply.data, here, units_of, warnings)
            if progress:
                progress(number + 1, len(windows))
    if progress and not windows:
        progress(1, 1)

    units = [unit for cue in bundle_cues for unit in units_of[cue.id]]
    for unit in units:
        if unit.skip_reason in PRESUMED_KNOWN and not unit.gloss:
            _use_dictionary(unit, lexicon)
    recurrence = Counter(unit.key for unit in units)
    for unit in units:
        unit.recurrence = recurrence[unit.key]
    if len(warnings) > MAX_WARNINGS:
        warnings[MAX_WARNINGS:] = [f"{len(warnings) - MAX_WARNINGS} more warnings left out"]
    analysis = AnalysisInfo(
        provider=provider.name if provider else "dictionary",
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        windows_total=len(windows), windows_failed=failed, seconds=round(time.monotonic() - started, 2),
        input_tokens=input_tokens, output_tokens=output_tokens, warnings=warnings)
    return Bundle(episode=info, analysis=analysis, cues=bundle_cues, units=units)


def evolve_glossary(bundle: Bundle, old: dict[str, str]) -> dict[str, str]:
    """The series glossary after this episode: names (kept as they are) and recurring terms.

    What this episode used comes first, so it survives the size limit. An old rendering is never changed.
    """
    cues = {cue.id: cue for cue in bundle.cues}
    names: Counter[str] = Counter()
    proper: set[str] = set()
    terms: Counter[str] = Counter()
    glosses: dict[str, str] = {}
    for unit in bundle.units:
        if unit.skip_reason == "propn":
            names[unit.surface] += 1
            # A capital in the middle of a sentence marks a name; at the start it marks nothing.
            cue = cues[unit.cue_id]
            before = cue.es[:cue.tokens[unit.token_start].start].rstrip()
            if unit.surface[:1].isupper() and before and before[-1] not in ".?!…¿¡\"«-—":
                proper.add(unit.surface)
        # Verbs are left out, their glosses belong to one form. Dictionary glosses are too unsure to repeat.
        elif (unit.skip_reason is None and unit.gloss_source == "llm"
              and (unit.kind == "phrase" or unit.pos in ("NOUN", "ADJ"))):
            terms[unit.dictionary_form] += 1
            glosses.setdefault(unit.dictionary_form, unit.gloss)

    glossary = {name: old.get(name, name) for name, _ in names.most_common() if name in proper}
    for term, count in terms.most_common():
        if count >= 2:
            glossary.setdefault(term, old.get(term, glosses[term]))
    for key, value in old.items():
        glossary.setdefault(key, value)
    return dict(list(glossary.items())[:GLOSSARY_MAX])


# Windows and prompt input


def split_windows(cues: list[BundleCue]) -> list[list[int]]:
    """Cue indices per LLM call: scene sized, cut at pauses, sentences kept whole."""
    sentences: list[list[int]] = []
    for index, cue in enumerate(cues):
        if sentences and _continues(cues[index - 1], cue) and len(sentences[-1]) < TARGET_CUES:
            sentences[-1].append(index)
        else:
            sentences.append([index])

    windows: list[list[int]] = []
    current: list[int] = []
    for sentence in sentences:
        if current:
            pause = cues[sentence[0]].start_ms - cues[current[-1]].end_ms
            if (len(current) >= TARGET_CUES or len(current) + len(sentence) > MAX_CUES
                    or (pause > GAP_MS and len(current) >= MIN_CUES)):
                windows.append(current)
                current = []
        current += sentence
    if windows and len(current) < MIN_CUES and len(windows[-1]) + len(current) <= MAX_CUES:
        windows[-1] += current  # not worth a call of its own
    elif current:
        windows.append(current)
    return windows


def _continues(previous: BundleCue, cue: BundleCue) -> bool:
    """Whether `cue` goes on with the sentence that `previous` started."""
    if cue.start_ms - previous.end_ms > GAP_MS:
        return False
    end = previous.es.rstrip().rstrip("\"'»”’)]")
    if end.endswith(("...", "…")):
        start = cue.es.lstrip("\"'«“¿¡([ ")
        return start.startswith(("...", "…")) or start[:1].islower()
    return not end.endswith((".", "?", "!"))


def _match_english(cues: list[BundleCue], english: list[Cue]) -> dict[int, str]:
    """English subtitle text per Spanish cue, matched by time because the numbering differs."""
    lines = sorted(english, key=lambda line: line.start_ms)
    matched = {}
    for cue in cues:
        texts = []
        for line in lines:
            if line.start_ms >= cue.end_ms:
                break
            overlap = min(cue.end_ms, line.end_ms) - max(cue.start_ms, line.start_ms)
            shorter = min(cue.end_ms - cue.start_ms, line.end_ms - line.start_ms)
            if overlap > min(500, shorter / 2):
                texts.append(_one_line(line.text))
        if texts:
            matched[cue.id] = " ".join(texts)
    return matched


def _select(units: list[Unit], lexicon) -> list[Unit]:
    """What gets a gloss: candidates, hard forms of frequent verbs, and a few frequent words with so
    many senses that this one may be an uncommon one."""
    chosen = {unit.id for unit in units if unit.skip_reason is None}
    seen: Counter[str] = Counter()
    many_senses: list[tuple[int, int, str]] = []
    for unit in units:
        if unit.skip_reason != "frequent":
            continue
        if unit.pos in VERB_POS and unit.form_difficulty >= HARD_FORM:
            chosen.add(unit.id)
        elif (senses := len(lexicon.senses(unit.lemma, unit.pos))) >= MANY_SENSES:
            # every word once before any word twice, then the most senses first
            many_senses.append((seen[unit.key], -senses, unit.id))
            seen[unit.key] += 1
    chosen.update(unit_id for *_, unit_id in sorted(many_senses)[:MAX_SENSE_CHECKS])
    return [unit for unit in units if unit.id in chosen]


def _payload(cues: list[BundleCue], window: list[int], sent: list[Unit], info: EpisodeInfo,
             glossary: dict[str, str] | None, english: dict[int, str]) -> dict:
    def line(cue: BundleCue) -> dict:
        # A space for a line break keeps every character offset.
        entry = {"id": cue.id, "es": cue.es.replace("\n", " ")}
        if cue.id in english:
            entry["english_subtitle"] = english[cue.id]
        return entry

    def describe(unit: Unit) -> dict:
        entry = {"id": unit.id, "cue_id": unit.cue_id, "es": unit.surface.replace("\n", " "),
                 "kind": unit.kind, "lemma": unit.lemma, "pos": unit.pos,
                 "dictionary_form": unit.dictionary_form}
        if form := unit.morph.model_dump(exclude_none=True):
            entry["form"] = form
        return entry

    first, last = window[0], window[-1]
    payload: dict = {"show": info.model_dump(exclude={"id"}, exclude_none=True)}
    if glossary:
        payload["glossary"] = glossary
    payload["context_before"] = [line(cue) for cue in cues[max(0, first - CONTEXT_CUES):first]]
    payload["cues"] = [line(cues[i]) for i in window]
    payload["context_after"] = [line(cue) for cue in cues[last + 1:last + 1 + CONTEXT_CUES]]
    payload["units"] = [describe(unit) for unit in sent]
    return payload


# Asking, with retry and cache


@dataclass
class _Reply:
    data: dict | None  # None: the window failed, see `problems`
    english: dict[int, str] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    problems: list[str] = field(default_factory=list)
    error: LLMError | None = None  # the provider itself failed, as opposed to its output


def _replies(provider: GlossProvider | None, payloads: list[dict],
             cache_dir: Path | None) -> Iterator[_Reply]:
    """The reply per window, in window order, asking for up to `provider.parallel` windows at once.

    Until the provider has answered one window it gets one at a time: the login is then refreshed by one
    run only, and a bad login or a used-up limit costs one call. Failed windows are "in a row" when they
    are neighbours in the episode, whichever reply came first. After a stop no window is started; those
    under way are waited for, so that what they cost is in the cache.
    """
    parallel = getattr(provider, "parallel", 1)
    stop_provider = getattr(provider, "stop", None)
    files = [_cache_file(Path(cache_dir), provider, window_prompt(payload)) if cache_dir else None
             for payload in payloads]
    replies: dict[int, _Reply] = {}  # by window number
    for number, (payload, file) in enumerate(zip(payloads, files, strict=True)):
        if file and (cached := _read_cache(file, [cue["id"] for cue in payload["cues"]])):
            replies[number] = cached
    queue = deque(number for number in range(len(payloads)) if number not in replies)
    running: dict[Future, int] = {}
    stopped: LLMError | None = None
    answered = False
    upto = 0
    # A thread starts its Codex run and waits for it: the run is told to end when the thread does.
    pool = ThreadPoolExecutor(parallel)
    try:
        while True:
            while not stopped and upto in replies:
                yield replies[upto]
                upto += 1
            while not stopped and queue and len(running) < (parallel if answered else 1):
                number = queue.popleft()
                running[pool.submit(_ask, provider, payloads[number], files[number])] = number
            if not running:
                break
            # Wake now and then: a signal handler only runs when this thread does.
            done, _ = wait(running, timeout=1.0, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=running.get):
                number = running.pop(future)
                error = None
                try:
                    reply = replies[number] = future.result()
                except (LLMRateLimited, LLMNotLoggedIn) as caught:
                    error = caught
                else:
                    if not reply.error:
                        answered = True
                    elif (row := _failed_in_a_row(replies, number)) >= MAX_FAILURES_IN_A_ROW:
                        error = LLMUnavailable(
                            f"{provider.name} failed on {row} windows in a row: {reply.error}")
                        error.__cause__ = reply.error
                # A limit or a bad login says more than "no answer": the job then waits for the right thing.
                if error and (not stopped or (isinstance(stopped, LLMUnavailable)
                                              and not isinstance(error, LLMUnavailable))):
                    stopped = error
                    if stop_provider:
                        stop_provider()
    except BaseException:  # cancelled or broken: the running calls are not waited for
        if stop_provider:
            stop_provider(kill=True)
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    if stopped:
        stopped.completed_windows = [
            {"window": number, "cue_ids": [cue["id"] for cue in payloads[number]["cues"]],
             "data": reply.data}
            for number, reply in sorted(replies.items()) if reply.data is not None]
        stopped.windows_total = len(payloads)
        raise stopped


def _failed_in_a_row(replies: dict[int, _Reply], number: int) -> int:
    """How many windows next to each other, `number` among them, the provider did not answer."""
    first = last = number
    while first - 1 in replies and replies[first - 1].error:
        first -= 1
    while last + 1 in replies and replies[last + 1].error:
        last += 1
    return last - first + 1


def _ask(provider: GlossProvider, payload: dict, cache: Path | None) -> _Reply:
    """One window, in a worker thread: it changes nothing but the cache file.

    A bad reply is asked for once more, with its faults listed.
    """
    ids = [cue["id"] for cue in payload["cues"]]
    input_tokens = output_tokens = 0
    problems: list[str] = []
    error: LLMError | None = None
    for _attempt in range(2):
        try:
            result = provider.complete(window_prompt(payload, problems), WINDOW_SCHEMA)
        except (LLMRateLimited, LLMNotLoggedIn):
            raise
        except LLMError as caught:
            input_tokens += caught.input_tokens
            output_tokens += caught.output_tokens
            problems = [str(caught)]
            if isinstance(caught, LLMBadOutput):
                continue
            error = caught
            break
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        english, problems = _read_cues(result.data, ids)
        if not problems:
            reply = _Reply(result.data, english, input_tokens, output_tokens)
            if cache:
                _write_cache(cache, reply)
            return reply
    return _Reply(None, input_tokens=input_tokens, output_tokens=output_tokens, problems=problems,
                  error=error)


def _read_cues(data: object, ids: list[int]) -> tuple[dict[int, str], list[str]]:
    """The English line per cue, and what is wrong with the reply."""
    found: dict[int, list[str]] = {cue_id: [] for cue_id in ids}
    for entry in _entries(data, "cues"):
        if isinstance(entry.get("id"), int) and entry["id"] in found:
            found[entry["id"]].append(_one_line(entry.get("en")))
    problems = []
    for cue_id, texts in found.items():
        if not texts:
            problems.append(f"cue {cue_id} is missing")
        elif len(texts) > 1:
            problems.append(f"cue {cue_id} appears {len(texts)} times")
        elif not texts[0]:
            problems.append(f"cue {cue_id} has no English")
    return {cue_id: texts[0] for cue_id, texts in found.items() if texts}, problems


def _cache_file(cache_dir: Path, provider: GlossProvider, prompt: str) -> Path:
    identity = [PROMPT_VERSION, provider.name, getattr(provider, "model", None),
                getattr(provider, "effort", None), WINDOW_SCHEMA, prompt]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return cache_dir / f"window-{digest[:32]}.json"


def _read_cache(path: Path, ids: list[int]) -> _Reply | None:
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        english, problems = _read_cues(stored["data"], ids)
        if problems:
            return None
        return _Reply(stored["data"], english, int(stored["input_tokens"]), int(stored["output_tokens"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_cache(path: Path, reply: _Reply) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    partial.write_text(json.dumps({"data": reply.data, "input_tokens": reply.input_tokens,
                                   "output_tokens": reply.output_tokens}), encoding="utf-8")
    partial.replace(path)  # a killed job never leaves half a file


# Applying a reply


def _entries(data: object, key: str) -> list[dict]:
    value = data.get(key) if isinstance(data, dict) else None
    return [entry for entry in value if isinstance(entry, dict)] if isinstance(value, list) else []


def _one_line(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _clean_gloss(value: object) -> str:
    """1 to 3 words without brackets or quotes, or "" when the value is not that."""
    if not isinstance(value, str):
        return ""
    text = _one_line(value.translate(str.maketrans("", "", "[](){}<>\"“”«»"))).strip(" '‘’.,;:!?-—")
    return text if 1 <= len(text.split()) <= 3 else ""


def _use_dictionary(unit: Unit, lexicon) -> None:
    from .inflect import dictionary_gloss

    unit.gloss = dictionary_gloss(lexicon, unit)
    unit.gloss_source = "dictionary" if unit.gloss else "none"


def _apply_units(data: dict, sent: list[Unit], cues: dict[int, BundleCue], lexicon,
                 warnings: list[str]) -> None:
    from .inflect import gloss_matches_form

    replies: dict[str, dict] = {}
    for entry in _entries(data, "units"):
        if isinstance(entry.get("id"), str):
            replies.setdefault(entry["id"], entry)
    if unknown := sorted(set(replies) - {unit.id for unit in sent}):
        warnings.append(f"ignored unknown unit ids: {', '.join(unknown[:5])}")
    for unit in sent:
        entry = replies.get(unit.id, {})
        gloss = _clean_gloss(entry.get("gloss"))
        if gloss and (gloss_matches_form(gloss, unit) or _adopt_other_reading(gloss, unit, lexicon)):
            unit.gloss, unit.gloss_source = gloss, "llm"
            if entry.get("uncommon_sense") is True:
                unit.uncommon_sense, unit.skip_reason = True, None
        else:
            warnings.append(f"{unit.id} {unit.surface!r}: gloss {entry.get('gloss')!r} rejected")
            _use_dictionary(unit, lexicon)
        _check_dictionary_form(unit, entry.get("dictionary_form"), warnings)
        unit.en_span = _find_span(cues[unit.cue_id], unit, entry.get("en_text"))


def _adopt_other_reading(gloss: str, unit: Unit, lexicon) -> bool:
    """"lanzamos" is present or past: a gloss that fits the other reading of the same verb corrects ours."""
    from .inflect import gloss_matches_form

    ours = unit.morph
    if unit.kind != "word" or unit.pos not in VERB_POS or ours.verb_form != "Fin":
        return False
    for entry in lexicon.forms(unit.surface):
        other = entry.morph
        if (entry.lemma != unit.lemma or entry.pos != "VERB" or entry.rare or other == ours
                or (other.verb_form, other.person, other.number) != ("Fin", ours.person, ours.number)
                or not gloss_matches_form(gloss, unit.model_copy(update={"morph": other}))):
            continue
        unit.morph = other.model_copy()
        unit.form_key = form_key(other, entry.irregular)
        unit.form_difficulty = form_difficulty(
            other, irregular=entry.irregular, surface_zipf=lexicon.zipf(unit.surface),
            lemma_zipf=lexicon.lemma_zipf(unit.lemma, "VERB"))
        return True
    return False


def _check_dictionary_form(unit: Unit, proposed: object, warnings: list[str]) -> None:
    """A verb may gain or lose -se, since only the context shows whether it is pronominal."""
    if unit.kind == "phrase":
        allowed = [unit.dictionary_form]
    elif unit.pos in VERB_POS:
        allowed = [unit.lemma, f"{unit.lemma}se"]
    else:
        return
    form = _one_line(proposed).casefold()
    match = next((ours for ours in allowed if ours.casefold() == form), None)
    if match:
        unit.dictionary_form = match
    elif form:
        warnings.append(f"{unit.id} {unit.surface!r}: kept {unit.dictionary_form!r}, not {form!r}")


def _find_span(cue: BundleCue, unit: Unit, en_text: object) -> tuple[int, int] | None:
    """Where `en_text` stands as whole words in the English line, nearest to the unit's position."""
    needle = _one_line(en_text)
    if not needle:
        return None
    pattern = rf"(?<!\w)(?<!\w['’]){re.escape(needle)}(?!['’]?\w)"
    found = list(re.finditer(pattern, cue.en)) or list(re.finditer(pattern, cue.en, re.IGNORECASE))
    if not found:
        return None
    middle = (cue.tokens[unit.token_start].start + cue.tokens[unit.token_end - 1].end) / 2
    target = middle / max(len(cue.es), 1) * len(cue.en)
    return min(found, key=lambda match: abs(sum(match.span()) / 2 - target)).span()


def _apply_phrases(data: dict, cues: dict[int, BundleCue], units_of: dict[int, list[Unit]],
                   warnings: list[str]) -> None:
    """Idioms the model found replace the word units they cover."""
    for entry in _entries(data, "phrases"):
        cue = cues.get(entry["cue_id"]) if isinstance(entry.get("cue_id"), int) else None
        text = _one_line(entry.get("es_text")).strip(_EDGE_PUNCTUATION)
        gloss = _clean_gloss(entry.get("gloss"))
        found = _locate_phrase(cue, text, units_of[cue.id]) if cue and text and gloss else None
        if found is None:
            warnings.append(f"phrase {text!r} dropped")
            continue
        (start, end), first, last, replaced = found
        verb = (next((unit for unit in replaced if unit.pos == "VERB"), None)
                or next((unit for unit in replaced if unit.pos == "AUX"), None))
        head = verb or next((unit for unit in replaced if unit.skip_reason is None), replaced[0])
        proposed = _one_line(entry.get("dictionary_form")).strip(_EDGE_PUNCTUATION)
        dictionary_form = (proposed or text).casefold()
        # Unlisted idioms are opaque: the rarest word less an idiom penalty, never its commonest word.
        zipf = phrase_zipf([unit.zipf for unit in replaced], verbal=verb is not None)
        phrase = Unit(
            id=f"{cue.id}:{first}-{last}", cue_id=cue.id, token_start=first, token_end=last,
            surface=cue.es[start:end], key=f"phrase:{dictionary_form}", kind="phrase",
            lemma=dictionary_form, pos=head.pos, dictionary_form=dictionary_form,
            morph=verb.morph.model_copy() if verb else Morph(),
            form_key=verb.form_key if verb else None,
            form_difficulty=verb.form_difficulty if verb else 0.0,
            zipf=zipf, z_eff=zipf, difficulty=word_difficulty(zipf), gloss=gloss, gloss_source="llm")
        phrase.en_span = _find_span(cue, phrase, entry.get("en_text"))
        kept = [unit for unit in units_of[cue.id] if unit not in replaced]
        units_of[cue.id] = sorted([*kept, phrase], key=lambda unit: unit.token_start)


def _locate_phrase(cue: BundleCue, text: str, units: list[Unit]):
    """The first place where `text` covers two or more whole words and only whole word units."""
    words = [token for token in cue.tokens if token.is_word]
    for match in re.finditer(re.escape(text), cue.es.replace("\n", " ")):
        inside = [token for token in words if match.start() <= token.start and token.end <= match.end()]
        if len(inside) < 2 or inside[0].start != match.start() or inside[-1].end != match.end():
            continue
        first, last = inside[0].i, inside[-1].i + 1
        replaced = [unit for unit in units if unit.token_start < last and unit.token_end > first]
        whole = all(unit.kind == "word" and first <= unit.token_start and unit.token_end <= last
                    for unit in replaced)
        if whole and any(unit.skip_reason != "propn" for unit in replaced):  # all propn: it is a name
            return match.span(), first, last, replaced
    return None
