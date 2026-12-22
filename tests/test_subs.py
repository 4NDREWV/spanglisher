from pathlib import Path

import pytest

from spanglisher.models import Cue
from spanglisher.subs import is_dialogue, load, parse, to_srt, wrap

FIXTURES = Path(__file__).parent / "fixtures"


def texts(cues):
    return [c.text for c in cues]


def test_srt_tolerant():
    raw = (
        "\ufeff7\r\n00:00:01.5 --> 00:00:02,000 X1:10 X2:20\r\nHola\r\n"
        "9\r\n00:00:03,000 --> 00:00:04,000\r\n1999\r\n\r\n"
        "12\r\n00:00:05,000 --> 00:00:06,000\r\n{\\an8}<i>Adiós</i>\r\n"
    )
    cues = parse(raw, "srt")
    assert texts(cues) == ["Hola", "1999", "Adiós"]
    assert [c.id for c in cues] == [7, 9, 12]
    assert (cues[0].start_ms, cues[0].end_ms) == (1500, 2000)


def test_renumber_on_duplicate_ids():
    raw = "1\n00:00:01,000 --> 00:00:02,000\nA\n\n1\n00:00:03,000 --> 00:00:04,000\nB\n"
    assert [c.id for c in parse(raw, "srt")] == [1, 2]


def test_vtt():
    raw = (
        "WEBVTT\n\nNOTE\n00:00:00.000 --> 00:00:01.000\nno\n\nSTYLE\n::cue { color: red }\n\n"
        "intro\n00:01.000 --> 00:02.500 align:start\n<v Ana>Hola &amp; adiós\n\n"
        "01:00:00.000 --> 01:00:01.000\nVale.\n"
    )
    cues = parse(raw, "vtt")
    assert texts(cues) == ["Hola & adiós", "Vale."]
    assert [(c.id, c.start_ms) for c in cues] == [(1, 1000), (2, 3_600_000)]


def test_ass():
    raw = (
        "[Script Info]\n\n[Events]\nFormat: Layer, Start, End, Style, Text\n"
        "Dialogue: 0,0:00:05.00,0:00:06.00,D,Bueno, vale\\hya.\n"
        "Comment: 0,0:00:01.00,0:00:02.00,D,no\n"
        "Dialogue: 0,0:00:01.00,0:00:02.50,D,{\\i1}Hola{\\i0},\\Ntío.\n"
        "Dialogue: 0,0:00:03.00,0:00:04.00,D,{\\pos(1,2)\\p1}m 0 0 l 1 1{\\p0}\n"
    )
    cues = parse(raw, "ass")
    assert texts(cues) == ["Hola,\ntío.", "Bueno, vale ya."]
    assert cues[0].end_ms == 2500


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("[música]", ""),
        ("(RISAS)", ""),
        ("♪ ♪", ""),
        ("(suspira) Vale.", "Vale."),
        ("Él (mi hermano) no.", "Él (mi hermano) no."),
        ("MARÍA: Hola.", "Hola."),
        ("♪ La vida es así ♪", "La vida es así"),
        ("- ¿Vienes?", "¿Vienes?"),
        ("—¿Vienes?\n–No.", "- ¿Vienes?\n- No."),
        ("- [risas]\n- No.", "No."),
        ("Es un físico-químico.", "Es un físico-químico."),
        ("-5 grados", "-5 grados"),
        ("- ANA: Sí.\n- LUIS: No.", "- Sí.\n- No."),
        ("Una cosa: no.", "Una cosa: no."),
    ],
)
def test_cleaning(raw, clean):
    cues = parse(f"1\n00:00:01,000 --> 00:00:02,000\n{raw}\n", "srt")
    assert texts(cues) == ([clean] if clean else [])


def test_is_dialogue():
    assert is_dialogue("<i>-Hola.</i>\n-Adiós.")
    assert not is_dialogue("- Hola.")


def test_load_cp1252(tmp_path):
    path = tmp_path / "a.srt"
    path.write_bytes("1\n00:00:01,000 --> 00:00:02,000\n¿Qué pasó?\n".encode("cp1252"))
    assert texts(load(path)) == ["¿Qué pasó?"]


def test_to_srt_round_trip():
    cues = [Cue(id=3, start_ms=3_661_002, end_ms=3_662_000, text="- Sí.\n- No.")]
    assert to_srt(cues).startswith("3\n01:01:01,002 --> 01:01:02,000\n")
    assert parse(to_srt(cues), "srt") == cues


def test_wrap():
    assert wrap("Hola\nmundo") == "Hola mundo"
    text = "No me puedo creer que te hayas dejado las llaves dentro del coche otra vez"
    lines = wrap(text).split("\n")
    assert len(lines) == 2
    assert all(len(line) <= 42 for line in lines)
    assert abs(len(lines[0]) - len(lines[1])) <= 8
    assert " ".join(lines) == text


def test_wrap_keeps_brackets_whole():
    text = "Echo de menos [I miss a lot] aquellos veranos en la playa"
    out = wrap(text, 24)
    assert "[I miss a lot]" in out
    assert all(len(line) <= 24 for line in out.split("\n"))
    assert all(len(line) <= 8 for line in wrap("x [a very long gloss] y", 8).split("\n"))


@pytest.mark.parametrize("name", ["sintel_es.srt", "tos_es.srt", "dialogo_es.srt", "dialogo_en.srt"])
def test_fixtures_parse(name):
    cues = load(FIXTURES / name)
    assert len(cues) > 20
    assert len({c.id for c in cues}) == len(cues)
    assert all(c.text and c.end_ms > c.start_ms for c in cues)


def test_dialogue_fixtures_align():
    es, en = load(FIXTURES / "dialogo_es.srt"), load(FIXTURES / "dialogo_en.srt")
    assert [(c.id, c.start_ms, c.end_ms) for c in es] == [(c.id, c.start_ms, c.end_ms) for c in en]
    assert all(1000 <= c.end_ms - c.start_ms <= 5000 for c in es)
    assert all(len(line) <= 42 for c in es + en for line in c.text.split("\n"))
