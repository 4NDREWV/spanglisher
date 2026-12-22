# Install

You install on the machine that runs Jellyfin. The image is built there, so it always matches the processor.

## Before you start

- Docker with Compose. Check with `docker compose version`.
- About 1 GB of free memory while an episode is analyzed.
- An administrator account in Jellyfin.
- Videos with Spanish text subtitles, inside the file or beside it. Image subtitles (PGS, VobSub) do not work.
- For good translations, a ChatGPT plan that includes Codex, or a Claude subscription.

## 1. Get the compose file

Save [`compose.yaml`](../compose.yaml) in a new folder on the server. It downloads and builds the rest from GitHub.

To build from a clone instead, for example to change the code:

```sh
git clone https://github.com/4NDREWV/spanglisher.git
cd spanglisher
```

Then add `GLOSSER_SOURCE=.` to the `.env` file of the next step.

## 2. Settings

Create a file named `.env` beside `compose.yaml`:

```ini
MEDIA_DIR=/srv/media
TZ=Europe/Madrid
```

- `MEDIA_DIR` is the folder with your shows on the server. If Jellyfin runs in Docker, it is the left side (`source`) of
  its media mount. A path with spaces works without quotes.
- `TZ` matters: a word counts as learned after correct answers on two different days.

All settings: [Configuration](CONFIGURATION.md).

## 3. Permissions

The container runs as user `1000:1000`. That user must be able to write in the media folder, because the glossed
subtitles are saved beside each video. Otherwise they are saved in the data volume, where Jellyfin does not see them.
To use another user, set `PUID` and `PGID` (see `id -u` and `id -g`) before the first start.

## 4. Start

```sh
docker compose up -d --build
```

The first start builds the dictionary. It downloads about 120 MB and takes a few minutes. The web app shows when it is
ready.

## 5. Set up on your phone

Open `http://<server>:8080`. Setup has three steps. The last two can be skipped and done later in Settings.

**Level.** Pick one, or check it with 40 words.

**Jellyfin.** The address is usually correct as it is, because the app runs on the same machine.

1. Press **Connect with Quick Connect**. The page shows a code.
2. In Jellyfin, signed in as an administrator, open your profile > **Quick Connect** and enter the code.

The app then creates its own API key in Jellyfin, named Glosser. If Quick Connect is turned off, open **Use an API key
instead** and paste a key from Dashboard > API Keys.

**ChatGPT.**

1. Press **Sign in with ChatGPT**, then copy the one-time code.
2. Open the sign-in page, sign in, and enter the code.
3. Return to the app. It notices when you are done.

If ChatGPT refuses the code, turn on device code login in ChatGPT under Settings > Security.

The same from a terminal:

```sh
docker exec -it glosser codex login --device-auth
```

## 6. Check

```sh
docker exec glosser glosser doctor
```

This tests the dictionary, the language model, the engines, Jellyfin and the media folder. On Asahi Linux it also shows
whether everything runs with 16 KB memory pages.

## Optional: Claude

Claude can be used instead of Codex, or as its backup.

1. Add `WITH_CLAUDE=1` to `.env`, then run `docker compose up -d --build`.
2. Sign in from a terminal on the server:

   ```sh
   docker exec -it glosser claude auth login
   ```

3. In the web app, under Settings > Translation, choose **Claude**, or leave **Automatic**.

There is no Claude sign-in button in the web app, because Anthropic's terms do not let other apps handle its login. Use
your own subscription. The app runs the unmodified `claude` program.

## Update

```sh
docker compose up -d --build
```

If you use a clone, run `git pull` first. Your login and history are in the `glosser-data` volume and are kept.

## Remove

```sh
docker compose down
```

Add `-v` to also delete the volume. **That permanently deletes your learning history and logins**, so export the history
first in Settings. The `*.Glossed.es.srt` files beside your videos stay until you delete them.
