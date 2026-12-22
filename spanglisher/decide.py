"""Choose which words of an episode get a bracket for this viewer."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from spanglisher import render
from spanglisher.learner import HELP_CUTOFFS, Learner
from spanglisher.models import Bundle, BundleCue, GlossChoice, Unit

HARD_FORM = 0.4  # form_difficulty from which a verb may get an infinitive hint
MAX_PER_CUE = 3
# Reading speed, characters per second. Higher than the usual 21 for subtitles, which cut 35 to 55% of the
# wanted glosses on the test files: the added words are in the viewer's own language and read fast.
MAX_CPS = 25.0
MAX_LINES = 3
# Skipped only as probably known, so a tap or a missed answer brings such a word back.
PRESUMED_KNOWN = ("frequent", "cognate")
# A frequent or cognate verb still needs its infinitive when the form is hard ("hubiera [HABER]").
HINT_SKIP_REASONS = (None, "function", *PRESUMED_KNOWN)


@dataclass
class _Candidate:
    unit: Unit
    key: str
    gloss: str
    infinitive: str
    score: float


def infinitive_hint(unit: Unit, learner: Learner, cutoff: float) -> str:
    """The capitalised dictionary form, when the verb form itself is likely to be a problem."""
    if not unit.form_key or unit.skip_reason not in HINT_SKIP_REASONS:
        return ""
    if unit.dictionary_form.casefold() == unit.surface.casefold():
        return ""
    hard = unit.form_difficulty >= HARD_FORM and learner.p_form_known(unit) < cutoff
    if not (hard or learner.form_missed(unit.form_key)):
        return ""
    return unit.dictionary_form.strip().upper()


def _candidate(unit: Unit, learner: Learner, cutoff: float) -> _Candidate | None:
    key = learner.key_of(unit)
    if learner.is_stopped(key):
        return None
    p_known = learner.p_known(unit)
    review = learner.is_review(key) and unit.skip_reason in (None, *PRESUMED_KNOWN)
    if unit.skip_reason is None:
        unknown = p_known < cutoff
    elif unit.skip_reason in PRESUMED_KNOWN:
        # Only what the viewer showed brings such a word back, never its frequency alone. A missed verb
        # form gets its meaning too, although the verb itself still counts as known.
        missed_form = unit.form_key and learner.form_missed(unit.form_key) and learner.is_missed(key)
        unknown = (p_known < cutoff and learner.is_doubted(key)) or bool(missed_form)
    else:
        unknown = False
    gloss = unit.gloss.strip() if review or (unknown and not learner.is_graduated(key)) else ""
    infinitive = infinitive_hint(unit, learner, cutoff)
    if not gloss and not infinitive:
        return None
    weight = 1 + 0.5 * math.log2(max(1, unit.recurrence))
    if gloss:
        # A skipped word only gets here because the viewer asked, so it ranks like a review word.
        urgency = max(1 - p_known, 0.5 if review or unit.skip_reason else 0.0)
    else:
        urgency = 0.5 * (1 - learner.p_form_known(unit))
    return _Candidate(unit, key, gloss, infinitive, urgency * weight)


def _fits(cue: BundleCue, picks: list[tuple[Unit, GlossChoice]], max_per_line: int) -> bool:
    """Whether the cue as displayed keeps the line cap and stays readable."""
    lines = render.gloss_text(cue, picks).split("\n")
    seconds = (cue.end_ms - cue.start_ms) / 1000
    return (
        len(lines) <= MAX_LINES
        and all(line.count("[") <= max_per_line for line in lines)
        and len(" ".join(lines)) <= MAX_CPS * seconds
    )


def choose_glosses(bundle: Bundle, learner: Learner, max_per_line: int = 2) -> dict[str, GlossChoice]:
    """Brackets by unit id. A word is glossed once per episode, twice if tapped as unknown in it."""
    cutoff = HELP_CUTOFFS[learner.settings.help]
    tapped = learner.tapped_unknown(bundle.episode.id)
    by_cue: dict[int, list[Unit]] = defaultdict(list)
    for unit in bundle.units:
        by_cue[unit.cue_id].append(unit)

    glossed: Counter[str] = Counter()
    hinted: Counter[tuple[str, str | None]] = Counter()
    choices: dict[str, GlossChoice] = {}
    for cue in bundle.cues:
        candidates = [c for unit in by_cue.get(cue.id, []) if (c := _candidate(unit, learner, cutoff))]
        picks: list[tuple[Unit, GlossChoice]] = []
        here: set[str] = set()
        for candidate in sorted(candidates, key=lambda c: (-c.score, c.unit.token_start)):
            if len(picks) == MAX_PER_CUE:
                break
            key, unit = candidate.key, candidate.unit
            if key in here:
                continue
            limit = 2 if key in tapped else 1
            gloss = candidate.gloss if glossed[key] < limit else ""
            infinitive = candidate.infinitive if hinted[key, unit.form_key] < limit else ""
            if not gloss and not infinitive:
                continue
            choice = GlossChoice(unit_id=unit.id, gloss=gloss, infinitive=infinitive)
            if not _fits(cue, [*picks, (unit, choice)], max_per_line):
                continue
            picks.append((unit, choice))
            here.add(key)
            glossed[key] += bool(gloss)
            hinted[key, unit.form_key] += bool(infinitive)
        choices.update((unit.id, choice) for unit, choice in sorted(picks, key=lambda p: p[0].token_start))
    return choices


def forecast(bundle: Bundle, choices: dict[str, GlossChoice]) -> dict:
    """How often brackets will appear. A "line" is one subtitle cue."""
    glosses, lines = len(choices), len(bundle.cues)
    if not glosses:
        per_gloss, text = None, "no glosses expected"
    else:
        per_gloss = round(lines / glosses, 1)
        if per_gloss >= 1.5:
            text = f"about 1 gloss per {round(lines / glosses)} lines"
        elif glosses / lines >= 1.5:
            text = f"about {round(glosses / lines)} glosses per line"
        else:
            text = "about 1 gloss per line"
    return {"glosses": glosses, "lines": lines, "lines_per_gloss": per_gloss, "text": text}
