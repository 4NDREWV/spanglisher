# Development

The design is in [the design document](../Spanish%20subtitle%20glosser%20and%20companion%20app.md), and the modules, HTTP
API and decisions are in [Architecture](ARCHITECTURE.md).

## Set up

You need Python 3.11 or newer and Node 22.

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pip install https://github.com/explosion/spacy-models/releases/download/es_core_news_sm-3.8.0/es_core_news_sm-3.8.0-py3-none-any.whl
.venv/bin/spanglisher build-lexicon      # 120 MB download, writes data/lexicon.sqlite
(cd web && npm ci && npm run build)
```

`ffmpeg` and `ffprobe` must be on `PATH`, or set `SPANGLISHER_FFMPEG` and `SPANGLISHER_FFPROBE`.

## Test

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
(cd web && npm test)
```

No test uses a real account: `tests/` contains imitations of Codex, Claude and Jellyfin. Tests that need the dictionary
are skipped until it is built.

Browser test of the web app, against a simulated server:

```sh
cd web
npx playwright-core install chromium   # once; or set CHROMIUM to a browser you have
PORT=8799 node mock.mjs &
BASE_URL=http://localhost:8799 node e2e.mjs
```

## Run without a TV

```sh
.venv/bin/python -m tests.fake_jellyfin --media DIR --port 8096
```

`SPANGLISHER_CODEX_BIN=tests/fake_codex.py` replaces Codex.

## One file, without the web app

```sh
docker exec spanglisher spanglisher gloss "/media/Show/Show S01E01.mkv" -o /data/out.srt --level A2
```

## Build the image from your checkout

```sh
SPANGLISHER_SOURCE=. docker compose build
```
