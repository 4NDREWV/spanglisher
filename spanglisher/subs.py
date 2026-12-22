"""Read, clean, write and re-wrap subtitles (SRT, VTT, ASS)."""

from __future__ import annotations

import html
import re
from pathlib import Path

from spanglisher.models import Cue

# (id or None, start_ms, end_ms, raw text)
_Raw = tuple[int | None, int, int, str]

_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{1,2})(?:[.,](\d{1,3}))?"
# Anything after the end time (coordinates, VTT cue settings) is ignored.
_TIMING = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}")

_HTML_TAG = re.compile(r"</?[a-zA-Z][^<>]*>|<\d[\d:.]*>")
_OVERRIDE = re.compile(r"\{[^{}]*\}")
_SRT_OVERRIDE = re.compile(r"\{\\[^{}]*\}")
_SQUARE = re.compile(r"\[[^\[\]]*\]")
_ROUND = re.compile(r"\(([^()]*)\)")
_SOUND_WORDS = re.compile(
    r"^\s*(?:m[uú]sica|risas?|r[ií]en?\b|sonido|ruido|aplausos|suspir\w+|grit[ao]\w*|llor\w+|llanto|jade\w+|"
    r"tos(?:e|en)?\b|gemidos?|gime\w*|gru[ñn]\w+|tel[eé]fono|timbre|disparos?|explosi[oó]n|golpes?|pasos|"
    r"campana\w*|sirena\w*|bocina|susurr\w+|carraspe\w+|resopl\w+|silbid\w+|murmull\w+|ladrid\w+|chirrid\w+|"
    r"estruendo|portazo|zumbido|canci[oó]n|music|laughs?|laughter|sighs?|applause)",
    re.IGNORECASE,
)
_SPEAKER = re.compile(r"^([-–—]*\s*)([A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑ0-9 .'ºª]{0,28}[A-ZÁÉÍÓÚÜÑ0-9.ºª]):(?=\s|$)\s*")
# A dash followed by a digit is a minus sign, not a speaker.
_DASH = re.compile(r"^(?:[-–—]+(?!\d)\s*)+")


def _ms(hours: str | None, minutes: str, seconds: str, fraction: str | None) -> int:
    total = (int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)) * 1000
    return total + int((fraction or "0").ljust(3, "0"))


def _timing(line: str) -> tuple[int, int] | None:
    match = _TIMING.match(line)
    if not match:
        return None
    groups = match.groups()
    return _ms(*groups[:4]), _ms(*groups[4:])


def _read_srt(text: str) -> list[_Raw]:
    lines = text.split("\n")
    marks = [(i, times) for i, line in enumerate(lines) if (times := _timing(line))]
    # The number directly above a timing line is that cue's index, with or without a blank line before it.
    indexed = {i for i, _ in marks if i > 0 and lines[i - 1].strip().isdigit()}
    cues = []
    for n, (i, (start, end)) in enumerate(marks):
        stop = len(lines)
        if n + 1 < len(marks):
            stop = marks[n + 1][0]
            if stop in indexed:
                stop -= 1
        body = "\n".join(line for line in lines[i + 1 : stop] if line.strip())
        ident = int(lines[i - 1].strip()) if i in indexed else None
        cues.append((ident, start, end, _SRT_OVERRIDE.sub("", body)))
    return cues


def _read_vtt(text: str) -> list[_Raw]:
    cues = []
    for block in re.split(r"\n[ \t]*\n", text):
        lines = block.strip("\n").split("\n")
        if re.match(r"(?:NOTE|STYLE|REGION)(?:\s|$)", lines[0]):
            continue
        for i, line in enumerate(lines):
            times = _timing(line)
            if times:
                ident = lines[i - 1].strip() if i > 0 else ""
                number = int(ident) if ident.isdigit() else None
                cues.append((number, *times, "\n".join(lines[i + 1 :])))
                break
    return cues


def _ass_text(text: str) -> str:
    """Remove override blocks and vector drawings, and turn ASS escapes into plain text."""
    kept = []
    drawing = False
    for part in re.split(r"(\{[^{}]*\})", text):
        if _OVERRIDE.fullmatch(part):
            for level in re.findall(r"\\p(\d+)", part):
                drawing = int(level) > 0
        elif not drawing:
            kept.append(part)
    return "".join(kept).replace("\\N", "\n").replace("\\n", " ").replace("\\h", " ")


def _read_ass(text: str) -> list[_Raw]:
    fields = ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
    events: list[tuple[int, int, str]] = []
    in_events = False
    for line in text.split("\n"):
        line = line.lstrip()
        if line.startswith("["):
            in_events = line.strip().lower() == "[events]"
        elif in_events and line.startswith("Format:"):
            fields = [name.strip().lower() for name in line[len("Format:") :].split(",")]
        elif in_events and line.startswith("Dialogue:"):
            values = line[len("Dialogue:") :].lstrip().split(",", len(fields) - 1)
            if len(values) != len(fields):
                continue
            row = dict(zip(fields, values))
            start = _timing(f"{row.get('start', '')} --> {row.get('end', '')}")
            if start:
                events.append((*start, _ass_text(row.get("text", ""))))
    # Events need not be in time order, and styled tracks often repeat a line on several layers.
    ordered = sorted(dict.fromkeys(events), key=lambda event: event[:2])
    return [(None, *event) for event in ordered]


def _is_sound(content: str) -> bool:
    letters = [c for c in content if c.isalpha()]
    all_caps = len(letters) > 1 and all(c.isupper() for c in letters)
    return all_caps or bool(_SOUND_WORDS.match(content))


def _clean_lines(raw: str) -> list[tuple[bool, str]]:
    """Cleaned non-empty lines as (had a speaker dash, text)."""
    text = raw.replace("\\N", "\n").replace("\\h", " ")
    text = _SRT_OVERRIDE.sub("", _HTML_TAG.sub("", text))
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"[♪♫♬♩]", "", text)
    text = _SQUARE.sub("", text)
    text = _ROUND.sub(lambda m: "" if _is_sound(m.group(1)) else m.group(0), text)
    lines = []
    for line in text.split("\n"):
        line = " ".join(line.split())
        line = _SPEAKER.sub(r"\1", line).strip()
        dash = _DASH.match(line)
        if dash:
            line = line[dash.end() :].strip()
        line = _SPEAKER.sub(r"\1", line).strip()
        if line.strip(":-–— "):
            lines.append((bool(dash), line))
    return lines


def is_dialogue(raw_text: str) -> bool:
    """True when two or more lines carry a speaker dash."""
    return sum(dashed for dashed, _ in _clean_lines(raw_text)) >= 2


def _clean(raw: str) -> str:
    lines = _clean_lines(raw)
    keep_dashes = sum(dashed for dashed, _ in lines) >= 2
    return "\n".join(f"- {line}" if dashed and keep_dashes else line for dashed, line in lines)


def parse(text: str, fmt: str) -> list[Cue]:
    """Parse subtitle text in format "srt", "vtt" or "ass" into cleaned cues."""
    readers = {"srt": _read_srt, "vtt": _read_vtt, "ass": _read_ass}
    reader = readers.get(fmt.lower().lstrip("."))
    if reader is None:
        raise ValueError(f"unknown subtitle format: {fmt!r}")
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = [(ident, start, end, body) for ident, start, end, raw in reader(text) if (body := _clean(raw))]
    ids = [ident for ident, *_ in cleaned]
    if None in ids or len(set(ids)) != len(ids):
        ids = list(range(1, len(cleaned) + 1))
    return [
        Cue(id=ident, start_ms=start, end_ms=end, text=body)
        for ident, (_, start, end, body) in zip(ids, cleaned)
    ]


def load(path: Path) -> list[Cue]:
    """Read a subtitle file, detecting its encoding and format."""
    path = Path(path)
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = data.decode("cp1252")
            except UnicodeDecodeError:
                text = data.decode("latin-1")
    head = text.lstrip("\ufeff \t\r\n")
    if head.startswith("WEBVTT"):
        fmt = "vtt"
    elif head.startswith(("[Script Info]", "[V4", "[Events]")):
        fmt = "ass"
    else:
        fmt = {".vtt": "vtt", ".ass": "ass", ".ssa": "ass"}.get(path.suffix.lower(), "srt")
    return parse(text, fmt)


def _timestamp(ms: int) -> str:
    seconds, ms = divmod(max(ms, 0), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def to_srt(cues: list[Cue]) -> str:
    return "".join(
        f"{cue.id}\n{_timestamp(cue.start_ms)} --> {_timestamp(cue.end_ms)}\n{cue.text}\n\n" for cue in cues
    )


def _chunks(paragraph: str, width: int) -> list[str]:
    """Split at spaces, keeping a bracketed group whole when it fits on a line."""
    spans = [m.span() for m in re.finditer(r"\[[^\[\]]*\]", paragraph)]
    chunks = []
    start = 0
    for space in [*(m.start() for m in re.finditer(" ", paragraph)), len(paragraph)]:
        if not any(a < space < b for a, b in spans):
            chunk = paragraph[start:space]
            chunks.extend([chunk] if len(chunk) <= width else chunk.split(" "))
            start = space + 1
    return chunks


def wrap(text: str, width: int = 42) -> str:
    """Re-wrap one paragraph into the fewest lines of at most `width` characters, as even as possible."""
    paragraph = " ".join(text.split())
    if len(paragraph) <= width:
        return paragraph
    chunks = _chunks(paragraph, width)
    # best[i] = (line count, sum of squared slack, end of first line) for chunks[i:]
    best: list[tuple[int, int, int]] = [(0, 0, 0)] * (len(chunks) + 1)
    for i in range(len(chunks) - 1, -1, -1):
        options = []
        length = -1
        for j in range(i + 1, len(chunks) + 1):
            length += len(chunks[j - 1]) + 1
            # A single word longer than the width gets a line of its own.
            if length > width and j > i + 1:
                break
            options.append((best[j][0] + 1, best[j][1] + max(width - length, 0) ** 2, j))
        best[i] = min(options)
    lines = []
    i = 0
    while i < len(chunks):
        j = best[i][2]
        lines.append(" ".join(chunks[i:j]))
        i = j
    return "\n".join(lines)
