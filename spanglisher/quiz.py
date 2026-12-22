"""Post-episode, warm-up and placement quizzes. The right answers stay in the learner database."""

from __future__ import annotations

import difflib
import math
import random
import re
import secrets
import unicodedata
from dataclasses import dataclass
from datetime import date

from spanglisher.decide import choose_glosses, infinitive_hint
from spanglisher.learner import HELP_CUTOFFS, Learner
from spanglisher.lexicon_build import FUNCTION_WORDS
from spanglisher.models import Bundle, BundleCue, Unit

SELF_CHOICES = ["Knew it", "Vaguely", "New"]
RATINGS = ["knew", "vaguely", "new"]
CHOICES = 4
POST_TARGET, POST_MAX = 12, 15
CARRY_MAX, WARMUP_SIZE, INFINITIVE_MAX = 2, 5, 3
SELF_SHARE = 0.2
PROBE_LO, PROBE_HI, PROBE_AIM = 0.5, 0.85, 0.68
PLACEMENT_SIZE, PLACEMENT_BANDS, PLACEMENT_RANKS = 40, 8, (100, 12000)
CONTENT_POS = ("NOUN", "VERB", "ADJ", "ADV")
MOVED = 0.05  # smallest change in probability worth reporting

_COARSE_TAGS = {"vulgar", "offensive", "derogatory"}
_BAD_TAGS = {"obsolete", "archaic", "dated", "rare", "historical", "slang"} | _COARSE_TAGS
_NOT_A_MEANING = re.compile(
    r"\b(alternative|synonym|equivalent|abbreviation|initialism|diminutive|augmentative|apocopic|form|"
    r"misspelling|spelling|inflection|clipping|compound)\b.*\bof\b"
    r"|^(plural|singular|feminine|masculine|past participle|gerund) of\b|^(used|see) |\bletter\b"
)
# Words that do not tell two glosses apart.
_FILLER = {
    "to", "a", "an", "the", "of", "be", "is", "are", "was", "were", "been", "will", "would", "i", "you", "he",
    "she", "it", "we", "they", "him", "her", "them", "me", "us", "my", "your", "his", "their", "have", "has",
    "had", "do", "does", "did", "some", "one",
}
_SPARE_GLOSSES = {
    "VERB": ["to walk", "to sell", "to sleep", "to build", "to wait", "to borrow"],
    "NOUN": ["window", "teacher", "river", "bread", "shoe", "cloud"],
    "ADJ": ["green", "narrow", "cheap", "quiet", "heavy", "round"],
    "ADV": ["slowly", "outside", "twice", "nearby", "early", "loudly"],
}


class QuizNotFound(KeyError):
    pass


@dataclass
class _Question:
    unit: Unit
    key: str
    sentence: str = ""
    highlight: list[int] | None = None
    format: str = "choice"
    glossed: bool = False


# --- gloss comparison and wrong answers ---------------------------------------------------------


def _short(gloss: str, words: int = 4) -> str:
    """A dictionary sense cut to a few words, or empty if it does not work as an answer option."""
    text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", "", gloss)
    text = " ".join(re.split(r"[;,:]", text)[0].split()).rstrip(".")
    text = re.sub(r"^(a|an|the) ", "", text)  # an article on one option only would give it away
    if not text or len(text.split()) > words or _NOT_A_MEANING.search(text.lower()):
        return ""
    return text


def _meanings(lexicon, lemma: str, pos: str | None, words: int = 4) -> list[str]:
    usable = (s for s in lexicon.senses(lemma, pos) if not _BAD_TAGS & set(s.tags))
    return list(dict.fromkeys(short for s in usable if (short := _short(s.gloss, words))))


def _words(gloss: str) -> frozenset[str]:
    tokens = re.findall(r"[a-z']+", gloss.lower())
    content = [t for t in tokens if t not in _FILLER] or [t for t in tokens if t != "to"]
    return frozenset(re.sub(r"(?<=\w{3})(ing|ed|es|s|e)$", "", t) for t in content)


def _similar(a: str, b: str) -> bool:
    """Whether two English options could both be taken as right."""
    words_a, words_b = _words(a), _words(b)
    if words_a & words_b:
        return True
    ratio = difflib.SequenceMatcher(None, " ".join(sorted(words_a)), " ".join(sorted(words_b))).ratio()
    return ratio >= 0.8


def _inflected(sense: str, unit: Unit) -> str:
    """A dictionary sense put into the unit's form, so that the form does not give the answer away."""
    try:
        from spanglisher.inflect import inflect_gloss
    except ImportError:
        return sense if unit.gloss.startswith("to ") else sense.removeprefix("to ")
    return inflect_gloss(sense, unit) or sense


def _shape(unit: Unit) -> tuple:
    morph = unit.morph
    if unit.pos == "VERB":
        third = morph.person == 3 and morph.number == "Sing"
        return (morph.verb_form, morph.mood, morph.tense, third)
    return (morph.number,)


class _Options:
    """Collects distinct wrong answers that are not a meaning of the target."""

    def __init__(self, lexicon, unit: Unit):
        self.lexicon = lexicon
        self.meanings = [unit.gloss, *_meanings(lexicon, unit.lemma, unit.pos)]
        self.target = {_words(m) for m in self.meanings[1:]}
        self.found: list[str] = []

    def full(self) -> bool:
        return len(self.found) >= CHOICES - 1

    def offer(self, text: str, lemma: str | None = None, pos: str | None = None) -> None:
        text = " ".join(text.split())
        if self.full() or not text or any(_similar(text, m) for m in [*self.meanings, *self.found]):
            return
        if text.startswith("to ") != self.meanings[0].startswith("to "):
            return  # "to fry" among bare verbs would give itself away
        if lemma and self.target & {_words(m) for m in _meanings(self.lexicon, lemma, pos)}:
            return  # a synonym: its dictionary meanings overlap the target's
        self.found.append(text)


def _wrong_glosses(unit: Unit, others: list[Unit], lexicon, rng: random.Random) -> list[str]:
    """This episode's other words of the same kind first, then dictionary words of similar frequency."""
    options = _Options(lexicon, unit)
    same = [
        u for u in others
        if u.pos == unit.pos and u.kind == unit.kind and u.lemma != unit.lemma and u.gloss
    ]
    rng.shuffle(same)
    same.sort(key=lambda u: (_shape(u) != _shape(unit), round(abs(u.zipf - unit.zipf), 1)))
    for other in same:
        if options.full():
            break
        gloss = other.gloss
        if other.pos == "VERB" and _shape(other) != _shape(unit):
            # Another verb's gloss in another tense would stand out, so inflect its plain meaning.
            if other.kind == "phrase":
                base = _short(lexicon.phrases().get(other.lemma, ""))
            else:
                base = next(iter(_meanings(lexicon, other.lemma, other.pos)), "")
            gloss = _inflected(base, unit) if base else ""
        options.offer(gloss, other.lemma, other.pos)
    if unit.kind == "phrase":
        phrases = sorted(lexicon.phrases().items())
        for _, gloss in rng.sample(phrases, min(30, len(phrases))):
            if short := _short(gloss):
                options.offer(_inflected(short, unit))
    pos = unit.pos if unit.pos in CONTENT_POS else "VERB" if unit.kind == "phrase" else None
    for spread in (0.4, 1.2, 9.0):
        if options.full():
            break
        rows = lexicon.sample_lemmas(unit.zipf - spread, unit.zipf + spread, pos, 30, rng.randrange(2**31))
        for lemma, lemma_pos, _ in rows:
            senses = _meanings(lexicon, lemma, lemma_pos)
            if senses and not options.full():
                options.offer(_inflected(senses[0], unit), lemma, lemma_pos)
    for gloss in _SPARE_GLOSSES.get(pos or "NOUN", []):
        options.offer(_inflected(gloss, unit))
    return options.found


def _wrong_infinitives(unit: Unit, others: list[Unit], lexicon, rng: random.Random) -> list[str]:
    # Any verb that could explain this form is a right answer too ("fue": ser and ir).
    banned = {unit.dictionary_form.casefold(), unit.lemma.casefold()}
    for word in unit.surface.split():
        banned |= {entry.lemma.casefold() for entry in lexicon.forms(word)}
    pool = list(dict.fromkeys(u.dictionary_form for u in others if u.form_key and u.kind == unit.kind))
    rng.shuffle(pool)
    rows = lexicon.sample_lemmas(unit.zipf - 1.0, unit.zipf + 1.0, "VERB", 30, rng.randrange(2**31))
    rows = rows or lexicon.sample_lemmas(0.0, 9.0, "VERB", 30, rng.randrange(2**31))
    pool += [lemma for lemma, _, _ in rows]
    usable = [w for w in dict.fromkeys(pool) if w.casefold() not in banned]
    if unit.dictionary_form.endswith("se"):  # or the ending gives the answer away
        usable = list(dict.fromkeys(w if w.endswith("se") or " " in w else f"{w}se" for w in usable))
        usable = [w for w in usable if w.casefold() not in banned]
    return usable[: CHOICES - 1]


def _item(number: int, q: _Question, others: list[Unit], lexicon, rng: random.Random) -> dict:
    """The stored form of a question: what is sent to the phone plus the answer and the unit."""
    unit, form, options, answer = q.unit, q.format, [], None
    if form == "infinitive":
        options = _wrong_infinitives(unit, others, lexicon, rng)
        right = unit.dictionary_form
        if len(options) < CHOICES - 1:
            form = "choice"
    if form == "choice":
        right = unit.gloss.strip()
        options = _wrong_glosses(unit, others, lexicon, rng) if right else []
        if len(options) < CHOICES - 1:
            form = "self_rating"
    if form == "self_rating":
        choices = list(SELF_CHOICES)
    else:
        choices = [right, *options]
        rng.shuffle(choices)
        answer = choices.index(right)
    return {
        "item_id": str(number), "format": form, "word": unit.surface, "sentence": q.sentence,
        "highlight": q.highlight, "choices": choices, "answer": answer, "key": q.key, "glossed": q.glossed,
        "unit": unit.model_dump(mode="json"),
    }


def _public(quiz_id: str, kind: str, items: list[dict]) -> dict:
    shown = ("item_id", "format", "word", "sentence", "highlight", "choices")
    public = [{name: item[name] for name in shown} for item in items]
    return {"quiz_id": quiz_id, "kind": kind, "items": public}


# --- post-episode and warm-up -------------------------------------------------------------------


def _highlight(cue: BundleCue, unit: Unit) -> tuple[str, list[int] | None]:
    tokens = cue.tokens[unit.token_start : unit.token_end]
    span = [tokens[0].start, tokens[-1].end] if tokens else None
    return cue.es.replace("\n", " "), span


def _from_context(key: str, context: dict) -> _Question:
    return _Question(Unit.model_validate(context["unit"]), key, context["sentence"], context["highlight"])


def _weight(p_known: float, recurrence: int) -> float:
    return (1 - p_known) * (1 + 0.5 * math.log2(max(1, recurrence)))


def _post_questions(bundle: Bundle, learner: Learner, rng: random.Random) -> list[_Question]:
    episode = bundle.episode.id
    cutoff = HELP_CUTOFFS[learner.settings.help]
    cues = {cue.id: cue for cue in bundle.cues}
    choices = choose_glosses(bundle, learner)
    tapped = learner.tapped_unknown(episode)

    def askable(unit: Unit) -> bool:
        return bool(unit.gloss or infinitive_hint(unit, learner, cutoff))

    def ask(unit: Unit, **extra) -> _Question:
        sentence, span = _highlight(cues[unit.cue_id], unit)
        return _Question(unit, learner.key_of(unit), sentence, span, **extra)

    # What the viewer saw in brackets or tapped.
    seen: dict[str, _Question] = {}
    for unit in bundle.units:
        key = learner.key_of(unit)
        choice = choices.get(unit.id)
        if (choice is None and key not in tapped) or learner.is_stopped(key) or not askable(unit):
            continue
        glossed = bool(choice and choice.gloss)
        if key not in seen or (glossed and not seen[key].glossed):
            seen[key] = ask(unit, glossed=glossed)
    shown = sorted(seen.values(), key=lambda q: (
        q.key not in tapped, -_weight(learner.p_known(q.unit), q.unit.recurrence)))

    carry = [
        _from_context(key, context)
        for key, context in learner.contexts(exclude_episode=episode).items()
        if key not in seen and not learner.is_stopped(key)
        and (learner.is_review(key) or learner.is_missed(key))
    ]
    carry = [q for q in carry if askable(q.unit)]
    carry.sort(key=lambda q: (not learner.is_review(q.key), learner.answered_day(q.key) or date.min))
    carry = carry[:CARRY_MAX]

    # Probes: words left without a bracket, preferably ones the model is least sure about.
    taken = set(seen) | {q.key for q in carry}
    probes: dict[str, _Question] = {}
    for unit in bundle.units:
        key = learner.key_of(unit)
        if unit.skip_reason or not unit.gloss or key in taken or key in probes or learner.is_graduated(key):
            continue
        probes[key] = ask(unit)

    def distance(q: _Question) -> tuple:
        p = learner.p_known(q.unit)
        return (not PROBE_LO <= p <= PROBE_HI, abs(p - PROBE_AIM), rng.random())

    probing = sorted(probes.values(), key=distance)

    total = min(POST_MAX, POST_TARGET + min(len(tapped), POST_MAX - POST_TARGET))
    main = total - len(carry)
    probe_count = min(len(probing), max(round(main / 3), main - len(shown)))
    picked_shown = shown[: main - probe_count]
    picked = picked_shown + probing[:probe_count] + carry

    # Probes stay meaning questions; hint-only and missed forms go first.
    hard = [q for q in picked_shown + carry if infinitive_hint(q.unit, learner, cutoff)]
    hard.sort(key=lambda q: (q.glossed, not learner.form_missed(q.unit.form_key)))
    for q in hard[:INFINITIVE_MAX]:
        q.format = "infinitive"
    easy = [q for q in picked_shown if q.format == "choice" and q.key not in tapped]
    for q in rng.sample(easy, min(len(easy), int(len(picked) * SELF_SHARE))):
        q.format = "self_rating"
    # Later warm-ups and carry-overs draw on everything seen or asked here.
    for q in [*seen.values(), *picked[: len(picked) - len(carry)]]:
        learner.save_context(q.key, episode, q.unit, q.sentence, q.highlight)
    rng.shuffle(picked)
    return picked


def _warmup_questions(bundle: Bundle, learner: Learner) -> list[_Question]:
    """Delayed recall of words from other episodes."""
    today = learner.today()
    just_asked = learner.quiz_keys(bundle.episode.id, "post", today)
    cutoff = HELP_CUTOFFS[learner.settings.help]
    ranked = []
    for key, context in learner.contexts(exclude_episode=bundle.episode.id).items():
        review = learner.is_review(key)
        if key in just_asked or learner.is_stopped(key) or (learner.is_graduated(key) and not review):
            continue
        # Stored units are read as plain dicts and parsed only where needed: there are thousands.
        unit = context["unit"]
        form = unit["form_key"]
        hint = bool(form and learner.form_missed(form)
                    and infinitive_hint(Unit.model_validate(unit), learner, cutoff))
        if not (hint or unit["gloss"]):
            continue
        answered = learner.answered_day(key)
        weight = _weight(learner.p_known_key(key, unit["z_eff"]), unit["recurrence"])
        # A word answered correctly once is one delayed answer away from being settled.
        order = (answered == today, not review, not learner.is_missed(key), not learner.correct_days(key),
                 answered is None, answered or date.min, not context["sentence"], -weight)
        ranked.append((order, key, hint, context))
    ranked.sort(key=lambda entry: entry[:2])
    questions = []
    for _, key, hint, context in ranked[:WARMUP_SIZE]:
        q = _from_context(key, context)
        if hint:
            q.format = "infinitive"
        questions.append(q)
    return questions


def build_quiz(bundle: Bundle, learner: Learner, lexicon, kind: str) -> dict:
    if kind not in ("post", "warmup"):
        raise ValueError(f"unknown quiz kind: {kind}")
    quiz_id = secrets.token_hex(8)
    rng = random.Random(quiz_id)
    # The snapshot: both kinds look at every word ever met, which is thousands after a few seasons.
    with learner.transaction(), learner.snapshot():
        if kind == "post":
            questions = _post_questions(bundle, learner, rng)
        else:
            questions = _warmup_questions(bundle, learner)
        items = [_item(n, q, bundle.units, lexicon, rng) for n, q in enumerate(questions, 1)]
        learner.save_quiz(quiz_id, kind, bundle.episode.id, items)
    return _public(quiz_id, kind, items)


# --- placement ----------------------------------------------------------------------------------


def _plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


def _placement_gloss(lexicon, lemma: str, pos: str) -> str:
    """One short, clear meaning that cannot be guessed from the spelling, or empty."""
    if len(lemma) < 3 or not lemma.isalpha() or not lemma.islower() or lemma in FUNCTION_WORDS:
        return ""
    # An ambiguous spelling, or a count mostly owed to another reading, would test the wrong thing.
    own = lexicon.lemma_zipf(lemma, pos)
    if own < lexicon.lemma_zipf(lemma) - 0.15 or lexicon.zipf(lemma) < own - 1.5:
        return ""
    if any(entry.lemma.casefold() != lemma for entry in lexicon.forms(lemma)):
        return ""
    if any(_COARSE_TAGS & set(sense.tags) for sense in lexicon.senses(lemma, pos)):
        return ""  # not a word to put in a test, whatever its other senses say
    meanings = _meanings(lexicon, lemma, pos, words=3)
    if not meanings or len(meanings) > 4 or meanings[0][0].isupper():  # demonyms and the like
        return ""
    first = _plain(meanings[0].removeprefix("to "))
    if difflib.SequenceMatcher(None, _plain(lemma), first).ratio() >= 0.6:
        return ""  # cognate
    return meanings[0]


def _placement_questions(lexicon, rng: random.Random) -> tuple[list[_Question], list[Unit]]:
    low, high = PLACEMENT_RANKS
    ranks = [round(low * (high / low) ** (i / (PLACEMENT_BANDS - 1))) for i in range(PLACEMENT_BANDS)]
    centres = [lexicon.zipf_at_rank(rank) for rank in ranks]
    half = max(0.1, abs(centres[0] - centres[-1]) / (PLACEMENT_BANDS - 1) / 2)
    per_band = PLACEMENT_SIZE // PLACEMENT_BANDS
    questions: list[_Question] = []
    spares: list[Unit] = []
    used: set[str] = set()
    for centre in centres:
        found = 0
        for spread in (half, half * 2, half * 4):
            rows = lexicon.sample_lemmas(
                centre - spread, centre + spread, None, 200, rng.randrange(2**31)
            )
            for lemma, pos, zipf in rows:
                if pos not in CONTENT_POS or lemma in used:
                    continue
                if not (gloss := _placement_gloss(lexicon, lemma, pos)):
                    continue
                used.add(lemma)
                unit = Unit(
                    id=f"placement:{len(used)}", cue_id=0, token_start=0, token_end=1, surface=lemma,
                    key=f"{lemma}|{pos}", lemma=lemma, pos=pos, dictionary_form=lemma, zipf=zipf, z_eff=zipf,
                    gloss=gloss,
                )
                if found < per_band:
                    questions.append(_Question(unit, unit.key))
                    found += 1
                else:
                    spares.append(unit)  # source of wrong answers
            if found >= per_band:
                break
    return questions, [q.unit for q in questions] + spares


def build_placement(learner: Learner, lexicon) -> dict:
    quiz_id = secrets.token_hex(8)
    rng = random.Random(quiz_id)
    questions, others = _placement_questions(lexicon, rng)
    rng.shuffle(questions)  # mixed difficulty, so the order does not bias the estimate
    items = [_item(n, q, others, lexicon, rng) for n, q in enumerate(questions, 1)]
    learner.save_quiz(quiz_id, "placement", None, items)
    return _public(quiz_id, "placement", items)


# --- grading ------------------------------------------------------------------------------------


def _answers_by_item(items: list[dict], answers: list) -> dict[str, int | None]:
    known = {item["item_id"]: item for item in items}
    given: dict[str, int | None] = {}
    for answer in answers:
        data = answer if isinstance(answer, dict) else answer.model_dump()
        item = known.get(str(data.get("item_id")))
        if item is None:
            continue
        choice = data.get("choice")
        if choice is not None and not (isinstance(choice, int) and 0 <= choice < len(item["choices"])):
            raise ValueError(f"item {item['item_id']}: choice {choice!r} is out of range")
        given.setdefault(item["item_id"], choice)
    return given


def _probability(learner: Learner, item: dict, unit: Unit) -> float:
    if item["format"] == "infinitive":
        return learner.p_form_known(unit)
    return learner.p_known_key(item["key"], unit.z_eff)


def _moved(item: dict, unit: Unit, before: float, after: float, learned: bool) -> dict | None:
    on_form = item["format"] == "infinitive"
    word = unit.dictionary_form.upper() if on_form else unit.dictionary_form
    if learned:
        return {"word": word, "direction": "up", "text": f"{word}: learned, no more glosses"}
    if abs(after - before) < MOVED:
        return None
    up = after > before
    what = " with this form" if on_form else ""
    return {
        "word": word, "direction": "up" if up else "down",
        "text": f"{word}: {'less' if up else 'more'} help{what} next time",
    }


def grade_quiz(quiz_id: str, answers: list, learner: Learner) -> dict:
    """Score a quiz and update the learner. Grading it again returns the first result and changes nothing.

    A choice left as null counts as not known. A null self rating, or an item left out, is ignored.
    """
    with learner.transaction():
        quiz = learner.load_quiz(quiz_id)
        if quiz is None:
            raise QuizNotFound(quiz_id)
        if quiz["result"] is not None:
            return quiz["result"]
        given = _answers_by_item(quiz["items"], answers)
        theta_before = learner.theta
        if quiz["kind"] == "placement":
            learner.begin_placement()
        score = total = 0
        results, moved = [], {}
        for item in quiz["items"]:
            if item["item_id"] not in given:
                continue
            choice, form = given[item["item_id"]], item["format"]
            if form == "self_rating" and choice is None:
                continue
            unit, key = Unit.model_validate(item["unit"]), item["key"]
            answer = 0 if form == "self_rating" else item["answer"]
            correct = choice == answer
            results.append({"item_id": item["item_id"], "correct": correct, "answer": answer})
            if form != "self_rating":
                total += 1
                score += correct
            before, graduated = _probability(learner, item, unit), learner.is_graduated(key)
            learner.record_answer(
                key, correct=correct, kind=quiz["kind"], z_eff=unit.z_eff, form_key=unit.form_key,
                episode_id=quiz["episode_id"], item_format=form, glossed=item["glossed"],
                rating=RATINGS[choice] if form == "self_rating" else None,
            )
            if quiz["kind"] != "placement":
                learned = not graduated and learner.is_graduated(key)
                if change := _moved(item, unit, before, _probability(learner, item, unit), learned):
                    moved[change["word"]] = change
        result = {
            "score": score, "total": total, "moved": list(moved.values()), "theta_before": theta_before,
            "theta_after": learner.theta, "results": results,
        }
        learner.finish_quiz(quiz_id, result)
        return result


def grade_placement(quiz_id: str, answers: list, learner: Learner) -> dict:
    return grade_quiz(quiz_id, answers, learner)
