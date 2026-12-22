# Spanish subtitle glosser and companion app

Dec 19, 2026

## Concept

A two-part tool for learning Spanish from TV: an analyzer that adds short English glosses to hard words in the Spanish subtitles, and a phone companion that shows full Spanish and English lines in sync, then quizzes you and uses the results to decide what to gloss next time. A hosted LLM, called once per episode, supplies contextual translation, sense-aware glosses and word alignment; rules and statistics handle difficulty scoring and the learner model.

The loop:

1. **Analyze** the episode once. The result is the same for every user.
2. **Personalize** by choosing which words to gloss from your level and quiz history.
3. **Watch.** The TV shows the Spanish subtitles with a short English gloss in brackets after each hard word; the phone shows full Spanish and English.
4. **Quiz** after the episode. Answers update what the system thinks you know.
5. **Repeat.** The next episode glosses fewer known words and more unknown ones.

Not in scope: a video player, downloading video or subtitles, a general flashcard app.

## User experience

Three surfaces serve one episode. The phone follows the TV’s playback position through Jellyfin.

| Surface | What it shows | Job |
| --- | --- | --- |
| TV | Spanish subtitles with a short English gloss in brackets after hard words: “Deja el paquete \[package\] en la esquina.” | Keep you in the show; resolve most gaps in 1 to 3 words. |
| Phone, during | Current line in Spanish and English. Glossed words and their English counterparts share a color. Tap any word for the full entry, or flag it as unknown. | Fallback when a bracket is not enough; glanceable, dark theme. |
| Phone, after | A 10 to 15 item quiz on the episode’s words, then a short summary of what moved. | Updates what gets glossed next. |

Gloss rules the TV subtitles follow:

- The gloss matches the form: “vendrán \[will come\]”, “paquetes \[packages\]”, “se dio cuenta \[realized\]”.
- Hard conjugations also show the infinitive in capitals after a semicolon: “nos dábamos \[we gave each other; DARSE\]”. If the verb is known but the form is not, the infinitive appears alone: “hubiera \[HABER\]”. A pronominal verb or phrase shows the whole unit (DARSE, DARSE CUENTA).
- A phrase is glossed once, at its end.
- A word is glossed at most once per episode unless you tap it again.
- Brackets lengthen lines, so the analyzer re-wraps to 42 characters per line and caps brackets per line (starting guess: 2), whether they hold a gloss, an infinitive or both.

## Subtitle processing pipeline

The analyzer is user-independent: it annotates every candidate word with difficulty features and gloss options, and leaves the decision of what to show to a later, per-user step.

1. **Parse and clean.** Read SRT, VTT or ASS. Strip tags, speaker dashes and sound cues such as “\[música\]”. Merge cues that split a sentence so the tagger sees whole sentences; keep original cue ids and timing. Image-based subtitles (PGS, VobSub) need OCR first.
2. **Tokenize, lemmatize, tag.** Use spaCy or Stanza for lemma, part of speech, tense, person and number. Split clitics: “dámelo” becomes da + me + lo.
3. **Find multiword units.** Match lemma sequences against a phrase list (“darse cuenta”, “echar de menos”, “por lo menos”) before single words. A match becomes one glossable unit.
4. **Skip what never needs a gloss.** Proper nouns, numbers, interjections, function words, and cognates.
5. **Score difficulty.** Features: Zipf frequency from a subtitle corpus, ELELex level, contextual diversity, word length, part of speech, cognate similarity, false-friend flag, and how often it recurs in this series. Output a score, not a yes/no. A frequency floor removes the most common words before anything goes to the LLM, except verbs in hard forms and frequent words with many dictionary senses, which the LLM checks for uncommon senses. Verbs also get a separate form-difficulty score: irregular stem or ending, a rare tense or mood, and how rare the surface form is next to its lemma.
6. **Pick a gloss.** The LLM receives each scene window with its Spanish lines and the candidate units, and returns an English line that conveys the meaning of the words actually spoken, plus a 1 to 3 word gloss and the dictionary form per candidate (the infinitive for verbs, with -se when pronominal, or the whole phrase for a multiword unit). It also flags a common word used in an uncommon sense; that unit is then treated as unknown whatever its frequency. The dictionary supplies the fallback gloss if the output fails validation.
7. **Inflect the gloss.** The LLM is asked for a gloss that matches the form (“will come”, “packages”). Rules check tense and number against the Spanish morphology and compare the returned infinitive with spaCy’s lemma; a difference is accepted when a clitic belongs to the verb (DARSE for dar), otherwise flagged. lemminflect builds the fallback glosses. Keep to 1 to 3 words.
8. **Align Spanish and English lines** at word level to produce the color links. The LLM returns the word mapping; code checks that every span points at real tokens and drops links that fail.
9. **Emit the episode bundle** (JSON): lines, timing, and every candidate with its features, gloss options and alignment.

Cognate rule: a word is skipped when it matches an English word after suffix mapping (-ción to -tion, -dad to -ty, -mente to -ly, -oso to -ous), unless it is on a false-friend list (embarazada, éxito, actual, librería, constipado, asistir). If the show’s English subtitles exist, they go to the LLM as context only, matched to Spanish cues by time overlap rather than cue number. They help with who is addressed, what a pronoun refers to and how names are rendered, but the translation is made from the Spanish words and never copied from them. Subtitle English is often shaped by line length and reading speed rather than meaning, so large disagreements are logged for the hand-check set instead of being resolved automatically.

## Data sources

Everything except the LLM is free or open, but the options are from memory and each license needs checking before use or sharing.

| Need | Candidate | Caveat |
| --- | --- | --- |
| Lemma, part of speech, morphology | spaCy Spanish models or Stanza | Trained mostly on written text; expect more errors on colloquial dialogue. |
| Word frequency | OpenSubtitles-derived Spanish frequency list, or SUBTLEX-ESP | Spoken-style corpora fit TV far better than written ones such as CREA. |
| Dictionary, senses, idioms, regional labels | Wiktionary, extracted with wiktextract (kaikki.org) | Share-alike license; sense lists are long and need ranking. |
| English inflection | lemminflect | Rare irregulars need a small override table. |
| English line | LLM translation of each scene window from the Spanish; the show’s English subtitles as context only, never shown | Needs network and LLM access at ingest time; output is checked, not trusted. |
| Word alignment | Returned by the LLM with the translation | Validated against token indices; a literal translation links better than an idiomatic one. |
| Cognates, false friends | Suffix rules plus a hand-kept false-friend list | Hand work, but a list of a few hundred covers most cases. |
| Idioms and phrases | Wiktionary idioms plus a hand-kept list | The LLM catches unlisted idioms; the list is a cross-check. |
| Regional slang | Wiktionary regional tags plus a per-show lexicon | Give the LLM the show’s country and a series glossary. |
| Verb form difficulty | Wiktionary inflection data (tense, mood, person) and a regular-conjugation generator to flag irregular forms | Spelling changes such as c to qu or z to c are regular and must not be flagged. |
| Learner level of a word | ELELex: Spanish word frequencies by CEFR level (A1 to C1), from textbook readings and graded readers | Reflects what textbooks teach, not TV dialogue; non-commercial license (CC BY-NC-SA 4.0). |

## Companion web app

A web app served by the companion service and opened on the phone over the home network.

**Sync.** The service reads the playback position from Jellyfin’s session API, so the phone follows play, pause, seek and resume with no manual start. Between polls the phone runs its own clock and re-anchors on each poll. Play, pause and seek buttons send commands through the same API to the Fire TV client, and tapping a line seeks the show to it. Manual fallback: a Start button, ±0.5 second offset nudges, and tap any line to jump the phone clock. Position reports from the client are periodic, so expect line-level accuracy rather than frame accuracy; a fixed offset setting absorbs the constant delay. Whether the Fire TV client accepts remote commands and how often it reports position both need confirming (to verify).

**Display.**

- Current line large, Spanish above English, the previous two lines faded.
- Dark theme by default, screen kept awake, large tap targets.
- English line mode: always, tap to reveal, or hidden.

**Color links.**

- Each glossed word or phrase and its English counterpart share a color.
- Palette of 5 to 6 color-blind-safe hues, assigned per line in order and reused on the next line, so color carries no fixed meaning.
- Color is never the only cue: pairs also get a matching underline style or number badge.
- Only high-confidence alignments are linked. A gloss without a reliable link shows as a dotted underline with the gloss beneath.

**Word sheet.** Tapping any word shows lemma, part of speech, senses and verb form, with buttons for “knew it”, “didn’t know”, “add to review” and “stop glossing this”. Taps on unglossed words are the best signal for words the model wrongly assumed you knew.

**Episode forecast.** Before an episode starts, the app shows what to expect at your level, for example “about 1 gloss per 3 lines”. It is computed from the cached analysis, your θ and the help setting, so it needs no extra processing.

**Word highlighting as spoken (optional).** Highlight each word or phrase on the phone as it is said. The spoken text is already known from the subtitles, so this is alignment rather than transcription, which is cheaper and more accurate. Options, cheapest first:

- **Interpolation.** Spread the words across each cue’s time window, weighted by syllable count. No audio processing; close on short cues, looser on long cues with pauses.
- **Whisper word timestamps.** Run whisper.cpp or faster-whisper (both run on CPU on arm64) over the episode’s Spanish audio, then match its words to the subtitle words by edit distance. Where they disagree, fall back to interpolation; subtitles often condense speech, so mismatches are normal.
- **Dedicated forced aligners** (WhisperX, stable-ts, Montreal Forced Aligner). More precise, but they bring PyTorch or Kaldi, which strains 8 GB, so run them on the laptop if used.

Social-video auto-captions use this same Whisper-style word timing, usually in the cloud. Locally, a batch job extracts the Spanish audio track with ffmpeg once per episode and stores per-word timings in the episode bundle. Music and effects reduce accuracy; vocal separation helps but is heavy, so skip it at first.

Limit: the clock caps the accuracy. Jellyfin’s position reports are periodic, so highlights can be off by a few tenths of a second or more. Treat them as a rhythm cue, not a karaoke bar. Run time per episode on the M1’s CPU needs measuring.

## Quiz and learner model

The model needs no training corpus of your own: word frequency gives a usable starting guess for every word, and quiz answers correct it from there.

**Starting level.** On first use you pick A1, A1.5, A2, B1 or B2; it can be changed in settings at any time. The level sets one thing, your starting θ. How much is glossed is a separate help setting. An optional placement test refines θ, and quiz evidence overrides it word by word as it builds up.

A word’s chance of being known is a logistic on its Zipf frequency z, the base-10 log of occurrences per billion words. θ is the Zipf frequency of the word at the level’s frequency rank, so that word has a 50% chance of being known; a lower θ means a larger vocabulary. s sets how gradual the transition is (starting guess 0.7 to 1.0 Zipf units).

```latex
P(\text{known} \mid w) = \sigma\!\left(\frac{z(w) - \theta_{\text{level}}}{s}\right)
```

| Level | Frequency rank that sets θ (starting guess) |
| --- | --- |
| A1 | 500 |
| A1.5 | 800 |
| A2 | 1,200 |
| B1 | 2,500 |
| B2 | 4,000 |

Difficulty also draws on [ELELex](https://cental.uclouvain.be/cefrlex/elelex/download/), a Spanish lexicon with word frequencies by CEFR level (A1 to C1), as a feature beside subtitle frequency. It reflects what textbooks teach rather than what TV characters say, and its license is non-commercial (CC BY-NC-SA 4.0), which suits personal use.

**Help amount.** A separate setting, Less, Default or More, sets the gloss cutoff: a word is glossed when P(known) is below 0.5, 0.7 or 0.85 (starting guesses). A “stop glossing this” button in the word sheet marks a word as known, so it is not glossed again unless reset. Infinitive hints follow the same level and help setting, so a lower level or more help shows more of them.

All numbers here are starting guesses to tune on the first episodes; frequency rank is only a rough stand-in for a CEFR level. At A1 the per-line cap will leave many unknown words unglossed in fast dialogue, so priority goes to words that recur in the series and the phone covers the rest.

**Model.**

- Each word or phrase has a probability that you know it: P(known) = sigmoid((z − θ) / s), where z is the word’s Zipf frequency, shifted by the analyzer’s other features (cognate, part of speech, ELELex level), and θ is the Zipf value at which a word is a coin flip for you.
- θ starts from the level you pick (see Starting level), optionally refined by a placement test of 30 to 50 words spread across frequency ranks, then updates after every quiz.
- Per-word evidence adjusts that word’s own estimate: quiz answers (strongest), “didn’t know” taps on unglossed words, “knew it” taps, and weak positive credit for meeting a word again without tapping.
- After roughly 100 to 200 answered items, the feature weights themselves can be fitted per user.
- Verb forms are tracked apart from their lemma: a “didn’t know” tap on a verb whose lemma you know counts against that kind of form (for example irregular preterites), not against the lemma.

**Gloss decision, at render time.** Gloss a unit when P(known) is below the cutoff set by the help amount (see Starting level), ranked by (1 − P(known)) × how often it recurs in the series, picked within each line up to the per-line cap, so hard lines get more glosses and easy lines get none. A word is graduated, and no longer glossed, after correct answers on two separate days. The infinitive hint follows its own rule: it appears when a verb form’s difficulty score is high or you have missed that kind of form before, whether or not the meaning is glossed.

**Quiz.**

- 10 to 15 items: about two thirds glossed words from this episode, about one third probes of words that were not glossed, and a few carry-overs from earlier episodes.
- Probes matter: without them the quiz only confirms what it already taught, and cannot detect words wrongly assumed known.
- Formats: the real subtitle line with the word highlighted and four English choices (distractors share part of speech and frequency band); and quick self-rating (knew it, vaguely, new). For hard verb forms, a variant asks for the infinitive. Cloze items can come later.
- An answer right after the episode mostly measures short-term memory, so it counts as weak evidence. Strong evidence comes from a 5-word warm-up at the start of the next episode.

**Tuning signals.** Gloss precision (share of glossed words you did not know) and miss rate (share of “didn’t know” taps that were unglossed). Adjust the cutoff until both are acceptable.

## Where the LLM fits

The LLM does the work that depends on context: translation, word sense, idioms, slang and alignment. Rules and statistics keep the jobs they do better: difficulty scoring and the learner model.

| Task | Handled by | Why |
| --- | --- | --- |
| Lemma and morphology | spaCy | Cheap and deterministic; gives the LLM structure to anchor on. |
| Frequency floor and difficulty score | Rules and frequency data | Cuts what is sent to the LLM; difficulty is judged from data, not by the model. |
| Full English line | LLM with scene context | Resolves pronouns, tone and slang that line-by-line translation misses. |
| Gloss and word sense | LLM | Picks the sense that fits the scene; dictionary gloss is the fallback. |
| Idioms and slang | LLM, told the show’s country | Catches phrases no list contains. |
| Word alignment | LLM, validated by code | Replaces an alignment model that would not fit in memory. |
| Gloss form check | Rules | Flags tense or number mismatches in LLM output. |
| Learner model, quiz, gloss decisions | Statistics | Per user, changes after every quiz, must be predictable. |

Run it once per episode at ingest and cache the result. The output is user-independent, so cost scales with episodes rather than users, and watching needs no network.

- Use a hosted model; the Mac mini cannot run a useful local one in about 1 GB. On a EUR 20 ChatGPT plan the service calls the Codex command-line tool in non-interactive mode (codex exec); an API key is the alternative.
- Send windows of roughly a scene with neighboring lines, the show’s country and variety of Spanish, and a growing series glossary of names and recurring terms.
- Request structured output and validate it in code: every span points at real tokens, glosses stay within 3 words, and a failed window retries once, then falls back to the dictionary gloss.
- Ask for a translation of the spoken words that stays close to the Spanish structure. An idiomatic one reads better but aligns worse, which costs color links. Pass any English subtitles as labeled context only and tell the model to translate from the Spanish.
- Keep a hand-checked set of 100 lines to catch regressions when the model or prompt changes.
- Measure usage and time per episode against the plan’s limits in Phase 0. Queue ingest jobs with backoff, and ingest only the next few episodes rather than a whole season at once.

## Architecture

Heavy language work runs once per episode and is identical for every user; personalization happens in the app, so no backend is required.

*Diagram: Heavy analysis runs once; personalization happens in the app (data flow · analyzer to app, 4 app components)*

+ Web app and companion service, on the media server
  + Live viewer · ES + EN lines, color links
  + Glossed subtitles · Written to Jellyfin library
  + Level setup · Pick a level; optional test
  + Learner model · Stored on server (SQLite)
  + Post-show quiz · Glossed words plus probes
+ Subtitle files · Spanish .srt (yours) · English .srt (optional)
+ Analyzer · spaCy + LLM per episode · Same output for every user
+ Episode bundle · Words, difficulty, glosses · Line timing and alignment
+ Subtitle files → Analyzer
+ Analyzer → Episode bundle
+ Episode bundle → Web app and companion service, on the media server: served to the app
+ Learner model → Live viewer: decides which words get a gloss
+ Level setup → Learner model
+ Post-show quiz → Learner model: answers update the model

The service runs on the media server next to Jellyfin, ideally as a container; the heavy analysis step can also run elsewhere. The companion service is Python (spaCy, a SQLite dictionary built from Wiktionary, and an LLM called at ingest through a headless command-line tool) and owns the analyzer, the learner model in SQLite, and subtitle file management. The web app is a thin TypeScript client opened on the phone over the home network; it keeps its own playback clock, so a Wi-Fi blip does not stall the subtitles.

Because the glossed .srt depends on your knowledge state, the service renders it. After each quiz it re-renders the next unwatched episodes, writes the files beside the videos, and asks Jellyfin to refresh them, so nothing is copied by hand. The service can also find episodes through Jellyfin’s API and extract embedded Spanish subtitles with ffmpeg. Taps on words in the live viewer also feed the learner model. Still open: the service needs write access to the media folders and a Jellyfin API key, and Jellyfin’s exact refresh and subtitle-upload endpoints need checking (to verify). The learner state also moves to the server, so keep a JSON export for backup.

**Resource budget** (Mac mini M1, Asahi Fedora, 8 GB RAM, about 1 GB free; figures are rough and get measured in Phase 0)

- The always-on service is a small web server plus SQLite and should stay in the low hundreds of MB.
- Analysis is a batch job: a short-lived process run on demand or when idle, with its steps in sequence rather than in parallel.
- Use the smaller spaCy Spanish models and keep PyTorch off the server.
- Translation and word alignment come from the LLM, so no translation or alignment model is loaded on the server.
- Build the Wiktionary SQLite database on the laptop and copy it over; lookups read from disk rather than memory.
- OCR of image subtitles, if ever needed, runs on the laptop.
- Hardware video acceleration on Asahi is likely missing (to verify), so a transcode or subtitle burn-in on this box would be slow. That is another reason to ship plain SRT and direct play.
- Test early: aarch64 builds of spaCy, and Asahi’s 16 KB memory pages, which break some native libraries built for 4 KB pages.
- Fallback: the analyzer is a separate job, so it can run on your laptop and upload the bundle to the service.

## Legal and content sourcing

The design keeps the tool out of the content-acquisition business. This is a design stance, not legal advice.

- You supply your own subtitle files; the tool does not download video or subtitles from streaming or subtitle sites.
- Episode bundles contain the show’s dialogue, so they stay private to you and are not shared or published. Ingest also sends the dialogue to the LLM provider, so check its data terms, and check that the plan’s terms allow scripted use of the command-line tool.
- Wiktionary data is share-alike: a dictionary database derived from it needs attribution and the same license if distributed.
- Check licenses for the frequency list and the Spanish NLP models before any distribution; none of this is verified here.

## MVP scope and phases

Build in the order that tests the riskiest assumption first: that LLM-produced glosses and alignment are accurate and cheap enough to trust.

| Phase | Build | Done when |
| --- | --- | --- |
| 0. Spike | Command-line tool: one Spanish .srt to a glossed .srt, using spaCy, frequency data and an LLM pass for translation and glosses, with the level as a command-line flag | You rate 100 glosses as correct, wrong sense or unneeded, and note plan usage and time per episode |
| 1. Phone viewer | Episode bundle with Spanish, English and alignment; Jellyfin-linked sync and playback controls; color links | You can watch a full episode without fighting the sync |
| 2. Learner loop | Level picker, optional placement test, quiz, learner model, glossed .srt rendered from your state | Episode 2 is glossed visibly differently because of episode 1’s quiz |
| 3. Quality | Series glossary, prompt tuning, regression set, fallback tuning | Wrong-sense rate drops on the same 100-line test set |
| 4. Optional | Word-by-word highlighting, review reminders | Each justified by measured misses |

## Risks and open questions

The target player is Jellyfin, which loads external subtitle files, so delivery is a file-naming and client-support question rather than a blocker.

**Risks**

- **TV playback.** Jellyfin picks up a subtitle file placed beside the video with a matching name (for example Show.S01E01.es.srt). Keep the original Spanish file under a different suffix so you can switch between plain and glossed in the player. The service writes the file and asks Jellyfin to refresh the item. The official Fire TV client most likely renders SRT as plain text with its own size and color settings, so write brackets as plain text and do not rely on italics or color; verify on your Fire Stick, including how it wraps long lines. Stay with SRT: other subtitle formats can trigger server-side burn-in on some clients.
- **Getting subtitles.** The service looks for a sidecar Spanish file first, then falls back to an embedded track extracted with ffmpeg. Among embedded tracks it prefers Spanish, not forced, and not hearing-impaired if there is a choice. Text tracks (SRT, ASS, mov\_text) convert directly; image tracks (PGS, VobSub) need OCR first and are the weakest case. The output is always a new sidecar file, since embedded tracks cannot be edited.
- **Reading load.** Brackets add text to cues that are already time-limited, so density caps matter more than coverage.
- **Alignment.** The LLM’s word mapping can be wrong or missing; validation drops bad links, so some lines show fewer.
- **Spoken Spanish.** Taggers trained on written text will mis-tag some dialogue.
- **Quiz contamination.** Immediate answers overstate retention; the delayed warm-up and unglossed probes address this.
- **LLM access.** A subscription has usage windows, and the provider’s terms on scripted use of its command-line tool need checking. A backlog of episodes can stall until the window resets.

**Questions for you**

1. For the embedded Spanish tracks, are they text (SRT, ASS) or image-based (PGS)? Running ffprobe on one episode answers it.
2. Which show, and which Spanish (Spain, Mexico, Argentina, other)? It sets the slang lexicon.
3. Do the English subtitles come as sidecar files or embedded tracks, like the Spanish ones?
4. Which starting level fits you, and how many glosses a minute feels right at it?
5. Does Jellyfin list your Fire TV client as remotely controllable while it plays? Its Sessions endpoint shows this, and it decides whether playback control and automatic sync work.
