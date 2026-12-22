# Configuration

Put these in a file named `.env` beside `compose.yaml`, then run `docker compose up -d`. Only `MEDIA_DIR` is required.
Jellyfin and the translation engines are set up on the web page.

## Media

| Variable | Default | Meaning |
| --- | --- | --- |
| `MEDIA_DIR` | required | The folder with your shows, on the server |
| `JELLYFIN_MEDIA_PATH` | found automatically | The same folder as Jellyfin sees it. Set it only if the app cannot find your files. |
| `PUID`, `PGID` | `1000` | User and group of the container. Must be able to write in the media folder. Set them before the first start, because the data volume keeps its owner. |

## Jellyfin and network

The `JELLYFIN_` variables are an alternative to the web page. A connection made on the page wins over them,
and so does choosing another user there. **Disconnect** on the page returns to these variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `JELLYFIN_API_KEY` | | From Jellyfin: Dashboard > API Keys |
| `JELLYFIN_URL` | `http://localhost:8096` | Where Jellyfin runs. The container uses the server's own network. |
| `JELLYFIN_USER` | the first user | Whose playback and watched episodes to follow |
| `SPANGLISHER_PORT` | `8080` | Port of the web app. Change it if another program uses 8080. |
| `SPANGLISHER_HOSTS` | | Extra host names for the web app, separated by commas. IP addresses and names such as `server`, `*.local` and `*.lan` always work. |
| `TZ` | `UTC` | Your time zone, such as `Europe/Madrid` |

## Translation engines

| Variable | Default | Meaning |
| --- | --- | --- |
| `SPANGLISHER_PROVIDER` | `auto` | Engine until you choose one in Settings: `auto`, `codex`, `claude` or `dictionary` |
| `SPANGLISHER_CODEX_MODEL` | `gpt-6.2-sol` | `default` lets Codex choose. `gpt-6-luna` is a little faster, but it missed more idioms in a small test. |
| `SPANGLISHER_CODEX_EFFORT` | `low` | Reasoning effort |
| `SPANGLISHER_CODEX_PARALLEL` | `4` | Parts of an episode sent at once, 1 to 8. Each uses about 125 MB of memory. |
| `SPANGLISHER_CLAUDE_MODEL` | `sonnet` | Model name or alias |
| `SPANGLISHER_CLAUDE_EFFORT` | `low` | Reasoning effort |
| `SPANGLISHER_CLAUDE_PARALLEL` | `2` | As above, 1 to 8 |

## Build and container

| Variable | Default | Meaning |
| --- | --- | --- |
| `WITH_CLAUDE` | `0` | `1` adds the `claude` program to the image. Needs `docker compose up -d --build`. |
| `SPANGLISHER_SOURCE` | this repository | Where the image is built from. `.` means the folder of `compose.yaml`. |
| `SPANGLISHER_MEM_LIMIT` | `1200m` | Memory limit of the container |

## Where things are

The `spanglisher-data` volume is `/data` in the container.

| Path | Content |
| --- | --- |
| `/data/codex`, `/data/claude` | Logins. Treat these, and `jellyfin.json`, like passwords. |
| `/data/jellyfin.json` | Jellyfin connection, with its key |
| `/data/learner.sqlite` | Level, answers and history |
| `/data/lexicon.sqlite` | Dictionary; can be rebuilt |
| `/data/bundles` | Analyzed episodes |
| `/data/work/out` | Glossed subtitles whose video folder is not writable |

Beside a video, the app writes only `<video>.Glossed.es.srt`.
