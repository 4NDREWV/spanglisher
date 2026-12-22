import { api, errorText } from "./api.ts";
import { h } from "./dom.ts";
import { episodesScreen } from "./episodes.ts";
import { quizScreen } from "./quiz.ts";
import { connectScreen, jellyfinScreen, settingsScreen, setupScreen } from "./settings.ts";
import type { Settings } from "./types.ts";
import { viewerScreen } from "./viewer.ts";

const root = document.getElementById("app")!;
let settings: Settings | null = null;
let leave: () => void = () => {};
let turn = 0;

async function route(): Promise<void> {
  const mine = ++turn;
  leave();
  leave = () => {};
  const [screen = "", id = "", extra = ""] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  try {
    // Placement changes the level on the server, so always read settings again.
    const fresh = await api.settings();
    if (mine !== turn) return;
    settings = fresh;
  } catch (error) {
    if (mine !== turn) return;
    if (!settings) {
      root.replaceChildren(h("p", { class: "error" }, errorText(error)), h("button", { type: "button", onclick: () => void route() }, "Try again"));
      return;
    }
  }
  if (!settings.onboarded && screen !== "setup" && screen !== "placement") {
    location.replace("#/setup");
    return;
  }
  window.scrollTo(0, 0);
  if (screen === "setup") leave = setupScreen(root, settings);
  else if (screen === "jellyfin") leave = jellyfinScreen(root);
  else if (screen === "connect") leave = connectScreen(root);
  else if (screen === "settings") leave = settingsScreen(root, settings);
  else if (screen === "watch" && id) leave = viewerScreen(root, id, settings);
  else if (screen === "quiz" && id) leave = quizScreen(root, id, extra === "warmup" ? "warmup" : "post");
  else if (screen === "placement") leave = quizScreen(root, null, "placement");
  else leave = episodesScreen(root);
  root.focus({ preventScroll: true });
}

window.addEventListener("hashchange", () => void route());
void route();
