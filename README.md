<div align="center">

# Spanglisher

**Learn Spanish from the TV you already watch.**

Short English glosses inside the Spanish subtitles on your TV, a synced companion on your phone,
and quizzes that decide what gets glossed next.

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/web-TypeScript-3178C6?logo=typescript&logoColor=white)
![Docker](https://img.shields.io/badge/docker-amd64%20%7C%20arm64-2496ED?logo=docker&logoColor=white)
![Jellyfin](https://img.shields.io/badge/works%20with-Jellyfin-00A4DC?logo=jellyfin&logoColor=white)

[Install](docs/INSTALL.md) · [Use](docs/USING.md) · [Configure](docs/CONFIGURATION.md) ·
[Troubleshoot](docs/TROUBLESHOOTING.md) · [Develop](docs/DEVELOPMENT.md)

</div>

---

On the TV, only the words you probably don't know get help:

```text
Debe de estar seguro de que ha movido el
dinero sin dejar rastro [without a trace].

El soporte del motor se
había desgastado [worn out]
```

On your phone, every line appears in Spanish and English, in sync with the TV, with matching words in matching colors.

<table>
  <tr>
    <td align="center"><img src="docs/images/viewer.png" width="200" alt="Phone view with synced Spanish and English lines and color-linked words"></td>
    <td align="center"><img src="docs/images/quiz.png" width="200" alt="Quiz question about a word from the episode"></td>
    <td align="center"><img src="docs/images/quiz-summary.png" width="200" alt="Quiz summary showing which words moved"></td>
    <td align="center"><img src="docs/images/sign-in.png" width="200" alt="Signing in with a one-time code"></td>
  </tr>
  <tr>
    <td align="center"><b>Follow along</b></td>
    <td align="center"><b>Quiz yourself</b></td>
    <td align="center"><b>See what moved</b></td>
    <td align="center"><b>Sign in from the page</b></td>
  </tr>
</table>

<sub>Screenshots show made-up sample episodes.</sub>

## Features

- **Glosses that fit the scene.** An LLM reads the dialogue, so `pintan genial` becomes "look", not "paint".
- **Made for Spain Spanish.** `vosotros`, attached pronouns (`dámelo`), idioms (`echar de menos`) and hard verb forms,
  with the infinitive when the form is the problem: `hubiera [HABER]`.
- **It adapts.** Quizzes, taps and what you have watched change what the next episode explains.
- **It works with your Jellyfin.** The glossed subtitles are an extra track. Your videos and original subtitles are
  never changed.
- **No API bill.** It uses your ChatGPT plan through Codex or, optionally, your Claude plan. Without either, a built-in
  dictionary supplies simpler glosses.
- **Small and local.** One container, for x86-64 and ARM64. Your learning history stays on your server.

## Quick start

You need Docker with Compose, Jellyfin, and videos with Spanish **text** subtitles.

1. Save [`compose.yaml`](compose.yaml) in a new folder on the media server.
2. Beside it, create a file named `.env` with the folder that holds your shows:

   ```ini
   MEDIA_DIR=/srv/media
   TZ=Europe/Madrid
   ```

3. Start it:

   ```sh
   docker compose up -d
   ```

4. Open `http://<server>:8080` on your phone. It asks for your level, connects to Jellyfin and signs in to ChatGPT.

The first start builds the dictionary, which takes a few minutes. Details: [Install](docs/INSTALL.md).

## How it works

```mermaid
flowchart LR
    A[Spanish subtitles<br>from the video] --> B[Language analysis<br>spaCy + Wiktionary]
    B --> C[Translation and glosses<br>Codex, Claude or dictionary]
    C --> D{What do<br>you know?}
    D --> E[Glossed subtitles<br>on the TV]
    C --> F[Phone companion]
    F --> G[Quizzes and taps]
    G --> D
```

The LLM runs once per episode. Deciding which words to gloss happens on your server afterwards, so a quiz can update the
subtitles of later episodes without another LLM call. More in [Architecture](docs/ARCHITECTURE.md).

## Good to know

- **Keep it on your home network.** The web app has no password.
- **Privacy.** Subtitle text goes to OpenAI or Anthropic during analysis, depending on the engine you use. Quiz answers
  and history do not.
- **Billing.** API keys are ignored and API-key logins are refused, so use counts against your plan only.
- **Glosses can be wrong.** They are machine-made. Tap a word to see its dictionary senses.
- **Not supported:** image subtitles (PGS, VobSub), languages other than Spanish, and more than one learner.

## Credits

- Dictionary: [Wiktionary](https://en.wiktionary.org) through [kaikki.org](https://kaikki.org), CC BY-SA. It is
  downloaded on your server and is not part of this repository.
- Word frequency: [FrequencyWords](https://github.com/hermitdave/FrequencyWords), from OpenSubtitles, CC BY-SA 4.0.
- Language model: [spaCy](https://spacy.io) `es_core_news_sm`, GPL 3.0. The image also contains FFmpeg and the
  Codex CLI, each under its own license.
- Test subtitles: *Sintel* and *Tears of Steel*, Blender Foundation, CC BY 3.0.
