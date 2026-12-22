import { api, errorText } from "./api.ts";
import { h, toast } from "./dom.ts";
import { groupEpisodes, lexiconText, noEngine, progressFraction } from "./logic.ts";
import type { Episode } from "./types.ts";

export function episodesScreen(root: HTMLElement): () => void {
  let alive = true;
  let timer = 0;
  let tvTimer = 0;
  let llmTimer = 0;
  let healthTimer = 0;
  let shown = "";
  const banner = h("div", { class: "now-slot" });
  const engine = h("div", { "aria-live": "polite" });
  const dictionary = h("p", { class: "muted", "aria-live": "polite" });
  const list = h("div", {}, h("p", { class: "muted" }, "Loading…"));
  root.replaceChildren(
    h("header", { class: "bar" }, h("h1", {}, "Episodes"), h("a", { class: "button quiet", href: "#/settings" }, "Settings")),
    banner,
    dictionary,
    engine,
    list,
  );

  const ingest = async (episode: Episode, button: HTMLButtonElement) => {
    button.disabled = true;
    try {
      await api.ingest(episode.id, episode.status !== "new");
      await load();
    } catch (error) {
      button.disabled = false;
      toast(errorText(error));
    }
  };

  const row = (e: Episode): HTMLElement => {
    const number = e.episode === null ? "" : `${e.episode}. `;
    // An earlier analysis stays open while a new one waits or after it failed.
    const title =
      e.viewable && e.status !== "ready"
        ? h("a", { class: "title", href: `#/watch/${encodeURIComponent(e.id)}` }, number + e.title)
        : h("span", { class: "title" }, number + e.title);
    if (e.status === "ready") {
      const link = h(
        "a",
        { class: "episode ready", href: `#/watch/${encodeURIComponent(e.id)}` },
        title,
        h(
          "span",
          { class: "meta" },
          h("span", { class: "tag ok" }, "Ready"),
          e.watched ? h("span", { class: "tag" }, "Watched") : null,
          e.translated ? null : h("span", { class: "tag warn" }, "no translation"),
        ),
        h("span", { class: "chevron", "aria-hidden": "true" }, "›"),
      );
      if (e.translated) return link;
      return h(
        "div",
        { class: "untranslated" },
        link,
        h("button", { type: "button", onclick: (ev: Event) => void ingest(e, ev.currentTarget as HTMLButtonElement) }, "Analyze again"),
      );
    }
    const busy = e.status === "queued" || e.status === "analyzing";
    const fraction = progressFraction(e.progress);
    const label = e.status === "queued" ? "Waiting to start" : "Analyzing";
    return h(
      "div",
      { class: "episode" },
      title,
      busy
        ? h(
            "span",
            { class: "meta progress" },
            h("span", {}, fraction === null || e.status === "queued" ? label : `${label} ${Math.round(fraction * 100)}%`),
            h("progress", { max: 1, value: e.status === "queued" ? 0 : fraction, "aria-label": `${label}: ${e.title}` }),
            // A queued job may carry a note, such as when it will try again. It is not a failure.
            e.status === "queued" && e.error ? h("span", { class: "muted" }, e.error) : null,
          )
        : h(
            "span",
            { class: "meta" },
            e.status === "error" ? h("span", { class: "error" }, e.error || "Analysis failed.") : h("span", { class: "tag" }, "Not analyzed"),
          ),
      busy
        ? null
        : h(
            "button",
            { type: "button", class: "primary", onclick: (ev: Event) => void ingest(e, ev.currentTarget as HTMLButtonElement) },
            e.status === "error" ? "Try again" : "Analyze",
          ),
    );
  };

  // Polls only while something is being analyzed, or after a failed request.
  const load = async () => {
    clearTimeout(timer);
    try {
      const episodes = await api.episodes();
      if (!alive) return;
      const data = JSON.stringify(episodes);
      if (data !== shown) {
        shown = data;
        list.replaceChildren(
          ...(episodes.length
            ? groupEpisodes(episodes).map((g) => h("section", {}, h("h2", {}, g.title), g.episodes.map(row)))
            : [h("p", { class: "muted" }, "No episodes found. Check the media folder or Jellyfin on the server.")]),
        );
      }
      if (episodes.some((e) => e.status === "queued" || e.status === "analyzing")) timer = window.setTimeout(load, 2000);
    } catch (error) {
      if (!alive) return;
      if (!shown) list.replaceChildren(h("p", { class: "error" }, `${errorText(error)} Trying again…`));
      timer = window.setTimeout(load, 5000);
    }
  };

  let playing = "";
  const checkTv = async () => {
    if (!document.hidden) {
      const p = await api.playback().catch(() => null);
      if (!alive) return;
      const next = p?.connected && p.episode_id ? JSON.stringify([p.episode_id, p.title]) : "";
      if (next !== playing) {
        playing = next;
        banner.replaceChildren(
          ...(next
            ? [h("a", { class: "now", href: `#/watch/${encodeURIComponent(p!.episode_id!)}` }, "Now playing: ", h("strong", {}, p!.title ?? "your TV"))]
            : []),
        );
      }
    }
    tvTimer = window.setTimeout(checkTv, 5000);
  };

  const checkDictionary = async () => {
    const health = await api.health().catch(() => null);
    if (!alive) return;
    if (health) {
      const { ok, note } = lexiconText(health);
      const text = ok ? "" : (note ?? "");
      if (dictionary.textContent !== text) dictionary.textContent = text;
      if (ok) return;
    }
    healthTimer = window.setTimeout(checkDictionary, 5000);
  };

  const checkEngine = async () => {
    const llm = await api.llm().catch(() => null);
    if (!alive || !llm) return;
    if (llm.codex.checking || llm.claude.checking) llmTimer = window.setTimeout(checkEngine, 2000);
    else if (noEngine(llm))
      engine.replaceChildren(
        h("a", { class: "no-engine", href: "#/settings" }, "No translation engine is signed in: glosses come from the dictionary."),
      );
  };

  void load();
  void checkTv();
  void checkEngine();
  void checkDictionary();
  return () => {
    alive = false;
    clearTimeout(timer);
    clearTimeout(tvTimer);
    clearTimeout(llmTimer);
    clearTimeout(healthTimer);
  };
}
