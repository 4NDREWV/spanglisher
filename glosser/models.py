"""Shared data contracts. Every module exchanges these types; change them only on purpose."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BUNDLE_VERSION = 1

Level = Literal["A1", "A1.5", "A2", "B1", "B2"]
Help = Literal["less", "default", "more"]


class Cue(BaseModel):
    """One subtitle cue. `text` is cleaned and keeps its line breaks as \\n."""

    id: int
    start_ms: int
    end_ms: int
    text: str


class Token(BaseModel):
    """A word or punctuation mark. `start`/`end` are character offsets into the cue's `es` text."""

    i: int
    text: str
    start: int
    end: int
    lemma: str
    pos: str  # Universal POS tag
    is_word: bool = True


class Morph(BaseModel):
    """Verb or noun morphology in Universal Dependencies values, None when not applicable."""

    verb_form: str | None = None  # Fin, Inf, Ger, Part
    mood: str | None = None  # Ind, Sub, Imp, Cnd
    tense: str | None = None  # Pres, Past (preterite), Imp (imperfect), Fut
    person: int | None = None
    number: str | None = None  # Sing, Plur


class Unit(BaseModel):
    """A glossable word or phrase occurrence. User-independent."""

    id: str  # "<cue_id>:<token_start>-<token_end>", token_end exclusive
    cue_id: int
    token_start: int
    token_end: int
    surface: str
    key: str  # learner-model identity: "tomar|VERB", or "phrase:darse cuenta"
    kind: Literal["word", "phrase"] = "word"
    lemma: str
    pos: str
    dictionary_form: str  # infinitive (with -se when pronominal), lemma, or whole phrase
    morph: Morph = Field(default_factory=Morph)
    form_key: str | None = None  # verbs only, e.g. "Ind.Past.irregular"
    zipf: float = 0.0  # lemma frequency, log10 per billion words
    z_eff: float = 0.0  # zipf shifted by cognate, part of speech, and similar features
    difficulty: float = 0.0  # 0 easy .. 1 hard, user-independent
    form_difficulty: float = 0.0  # 0 easy .. 1 hard, verbs only
    recurrence: int = 1  # occurrences of `key` in this episode
    false_friend: bool = False
    cognate: bool = False
    skip_reason: str | None = None  # propn, number, intj, function, cognate, frequent; None = candidate
    gloss: str = ""  # 1 to 3 English words matching the Spanish form
    gloss_source: Literal["llm", "dictionary", "none"] = "none"
    uncommon_sense: bool = False
    en_span: tuple[int, int] | None = None  # character offsets into the cue's `en` text


class BundleCue(BaseModel):
    id: int
    start_ms: int
    end_ms: int
    es: str
    en: str = ""  # empty when no translation is available
    tokens: list[Token] = Field(default_factory=list)


class EpisodeInfo(BaseModel):
    id: str
    title: str
    series: str | None = None
    season: int | None = None
    episode: int | None = None


class AnalysisInfo(BaseModel):
    provider: str  # "codex", "dictionary", ...
    created_at: str
    windows_total: int = 0
    windows_failed: int = 0
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    warnings: list[str] = Field(default_factory=list)


class Bundle(BaseModel):
    """User-independent result of analyzing one episode."""

    version: int = BUNDLE_VERSION
    episode: EpisodeInfo
    analysis: AnalysisInfo
    cues: list[BundleCue]
    units: list[Unit]


class Settings(BaseModel):
    level: Level = "A2"
    help: Help = "default"
    offset_ms: int = 0
    english_mode: Literal["always", "tap", "hidden"] = "always"
    onboarded: bool = False


class GlossChoice(BaseModel):
    """What the TV subtitle shows for one unit. `gloss` or `infinitive` may be empty, never both."""

    unit_id: str
    gloss: str = ""
    infinitive: str = ""  # upper case, e.g. "DARSE"
