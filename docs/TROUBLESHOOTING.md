# Troubleshooting

Start with these two. The first checks every part, and the second shows recent messages.

```sh
docker exec spanglisher spanglisher doctor
docker compose logs --tail 100 spanglisher
```

| Problem | What to do |
| --- | --- |
| The page does not open from the phone | Allow the port in the server's firewall. On Fedora: `sudo firewall-cmd --add-port=8080/tcp --permanent`, then `sudo firewall-cmd --reload`. |
| "address already in use" | Another program uses the port. Set `SPANGLISHER_PORT` in `.env`. |
| "The host name ... is refused" | Open the app by IP address, or add the name to `SPANGLISHER_HOSTS`. |
| "The dictionary is being built" | Wait a few minutes. If it fails, the reason is in Settings, and the app tries again by itself. |
| ChatGPT refuses the one-time code | Turn on device code login in ChatGPT under Settings > Security, then start again. A code works for 15 minutes. |
| No episodes | Look at Settings > Jellyfin. If your files were not found, check `MEDIA_DIR`, or set `JELLYFIN_MEDIA_PATH` to the folder as Jellyfin sees it. |
| Jellyfin's Quick Connect does not work | Turn it on in Jellyfin's Dashboard > General, or paste an API key. The account that enters the code must be an administrator. |
| "No Spanish subtitle found" | The video has no Spanish text track. Image subtitles must first be converted with OCR. |
| No **Glossed** track on the TV | Refresh the item in Jellyfin and reopen the video. If the media folder is not writable, `doctor` says so. |
| The phone does not follow the TV | Some TV apps do not report their position. Use **Start** and the half-second buttons. |
| An episode says it is waiting | Your plan's limit is reached, or the engine does not answer. It continues by itself with the parts that are left. |
| Analysis stops, or the server runs out of memory | Set `SPANGLISHER_CODEX_PARALLEL=2`. |
| Glosses but no English lines | No engine was signed in during the analysis. Sign in, then press **Analyze again**. |
