"""Write the chosen brackets into the Spanish lines and produce the glossed .srt. Plain text only."""

from __future__ import annotations

import re
from collections import defaultdict

from spanglisher.models import Bundle, BundleCue, Cue, GlossChoice, Unit

LINE_WIDTH = 42
# A speaker dash starts a new line that must not merge with the one before. "-5" is a number.
_DASH = re.compile(r"^[-–—]+(?!\d)\s*")
_TRAILING = ".,;:!?…»”\")]}—- \n"  # punctuation a bracket goes before; not the apostrophe of "pa'"
_MARKUP = re.compile(r"<[^<>]*>|[\[\]{}<>]")
_GLUE = "\ue000"  # stands for the space before a bracket while wrapping, to keep it with its word


def _clean(text: str) -> str:
    return " ".join(_MARKUP.sub("", text).split())


def bracket(choice: GlossChoice) -> str:
    """"[gloss; INFINITIVE]", "[gloss]" or "[INFINITIVE]"; empty if there is nothing to show."""
    inside = "; ".join(part for part in (_clean(choice.gloss), _clean(choice.infinitive)) if part)
    return f"[{inside}]" if inside else ""


def _insert_at(cue: BundleCue, unit: Unit) -> int | None:
    """Offset right after the unit's last word."""
    words = [token for token in cue.tokens[unit.token_start : unit.token_end] if token.is_word]
    if not words:
        return None
    end = min(words[-1].end, len(cue.es))
    while end > words[-1].start and cue.es[end - 1] in _TRAILING:
        end -= 1
    while end < len(cue.es) and cue.es[end].isalnum():  # never split a word
        end += 1
    return end


def _rewrap(text: str) -> str:
    from spanglisher import subs

    speakers: list[list[str]] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if speakers and not _DASH.match(line):
            speakers[-1].append(line)
        else:
            speakers.append([line])
    wrapped = []
    for lines in speakers:
        joined = " ".join(lines)
        dash = _DASH.match(joined)
        prefix = dash.group() if dash else ""
        wrapped.append(prefix + subs.wrap(joined[len(prefix) :], LINE_WIDTH - len(prefix)))
    return "\n".join(wrapped)


def gloss_text(cue: BundleCue, picks: list[tuple[Unit, GlossChoice]]) -> str:
    """The cue's Spanish text with brackets, re-wrapped. Without brackets it is returned unchanged."""
    inserts = []
    for unit, choice in picks:
        position, label = _insert_at(cue, unit), bracket(choice)
        if position is not None and label:
            inserts.append((position, label))
    if not inserts:
        return cue.es
    text = cue.es
    for position, label in sorted(inserts, reverse=True):
        text = f"{text[:position]}{_GLUE}{label}{text[position:]}"
    return _rewrap(text).replace(_GLUE, " ")


def render_srt(bundle: Bundle, choices: dict[str, GlossChoice]) -> str:
    from spanglisher import subs

    picks: dict[int, list[tuple[Unit, GlossChoice]]] = defaultdict(list)
    for unit in bundle.units:
        if unit.id in choices:
            picks[unit.cue_id].append((unit, choices[unit.id]))
    return subs.to_srt(
        [
            Cue(id=cue.id, start_ms=cue.start_ms, end_ms=cue.end_ms, text=gloss_text(cue, picks[cue.id]))
            for cue in bundle.cues
        ]
    )
