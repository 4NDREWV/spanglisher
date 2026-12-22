import { api, errorText } from "./api.ts";
import { choiceGroup, h, toast } from "./dom.ts";
import { jellyfinPanel } from "./jellyfin.ts";
import { llmPanel } from "./llm.ts";
import { formatOffset, lexiconText } from "./logic.ts";
import type { EnglishMode, Health, Help, Level, Settings } from "./types.ts";

const LEVELS: { value: Level; label: string; hint: string }[] = [
  { value: "A1", label: "A1", hint: "Just starting. You know greetings and very common words." },
  { value: "A1.5", label: "A1.5", hint: "You follow simple, slow sentences about daily life." },
  { value: "A2", label: "A2", hint: "You handle everyday topics, but TV is still fast." },
  { value: "B1", label: "B1", hint: "You get the gist of most scenes and miss some words." },
  { value: "B2", label: "B2", hint: "You follow most dialogue apart from slang and rarer words." },
];

const HELP: { value: Help; label: string; hint: string }[] = [
  { value: "less", label: "Less", hint: "Only likely unknowns" },
  { value: "default", label: "Default", hint: "A balance" },
  { value: "more", label: "More", hint: "Gloss when unsure" },
];

const MODES: { value: EnglishMode; label: string }[] = [
  { value: "always", label: "Always" },
  { value: "tap", label: "Tap to reveal" },
  { value: "hidden", label: "Hidden" },
];

// Offer sign-in only when neither engine has one. If that cannot be told, go on to the episodes.
const translationStep = () =>
  api.llm().then((llm) => (llm.codex.logged_in || llm.claude.logged_in ? "#/" : "#/connect"), () => "#/");

export function setupScreen(root: HTMLElement, settings: Settings): () => void {
  let level = settings.level;
  let help = settings.help;
  const finish = async (next: () => string | Promise<string>, button: HTMLButtonElement) => {
    button.disabled = true;
    try {
      Object.assign(settings, await api.saveSettings({ level, help, onboarded: true }));
      location.hash = await next();
    } catch (error) {
      button.disabled = false;
      toast(errorText(error));
    }
  };
  // Jellyfin is next, unless it is connected already or that cannot be told.
  const afterStart = () =>
    api.jellyfin().then((j) => (j.connected ? translationStep() : "#/jellyfin"), translationStep);
  const action = (label: string, next: () => string | Promise<string>, cls: string) =>
    h("button", { type: "button", class: `${cls} wide`, onclick: (e: Event) => void finish(next, e.currentTarget as HTMLButtonElement) }, label);
  root.replaceChildren(
    h("header", { class: "bar" }, h("h1", {}, "Set up")),
    h("p", { class: "muted" }, "Pick a starting point. Quizzes adjust it as you go."),
    choiceGroup("Your Spanish level", "level", LEVELS, level, (v) => (level = v), "column"),
    choiceGroup("How much help", "help", HELP, help, (v) => (help = v)),
    action("Start", afterStart, "primary"),
    action("Check my level (40 words)", () => "#/placement", ""),
  );
  return () => {};
}

export function jellyfinScreen(root: HTMLElement): () => void {
  const next = h(
    "button",
    { type: "button", class: "wide", onclick: () => void translationStep().then((hash) => next.isConnected && (location.hash = hash)) },
    "Skip for now",
  );
  const without = h("p", { class: "muted" }, "Without Jellyfin the app cannot follow the TV.");
  const panel = jellyfinPanel({
    onStatus: ({ connected }) => {
      without.hidden = connected;
      next.textContent = connected ? "Continue" : "Skip for now";
      next.classList.toggle("primary", connected);
    },
  });
  root.replaceChildren(h("header", { class: "bar" }, h("h1", {}, "Jellyfin")), without, panel.element, next);
  return panel.stop;
}

export function connectScreen(root: HTMLElement): () => void {
  const next = h("button", { type: "button", class: "wide", onclick: () => (location.hash = "#/") }, "Skip for now");
  const without = h("p", { class: "muted" }, "Without an engine you get dictionary glosses and no English lines.");
  const panel = llmPanel({
    full: false,
    onStatus: (llm) => {
      const ready = llm.codex.logged_in || llm.claude.logged_in;
      without.hidden = ready;
      next.textContent = ready ? "Continue" : "Skip for now";
      next.classList.toggle("primary", ready);
    },
  });
  root.replaceChildren(
    h("header", { class: "bar" }, h("h1", {}, "Translation")),
    without,
    panel.element,
    next,
  );
  return panel.stop;
}

export function settingsScreen(root: HTMLElement, settings: Settings): () => void {
  let alive = true;
  const save = async (changes: Partial<Settings>) => {
    try {
      Object.assign(settings, await api.saveSettings(changes));
    } catch (error) {
      toast(`Not saved. ${errorText(error)}`);
      if (alive) draw();
    }
    if (alive) offsetText.textContent = formatOffset(settings.offset_ms);
  };
  const nudge = (ms: number) => {
    settings.offset_ms = ms;
    offsetText.textContent = formatOffset(ms);
    void save({ offset_ms: ms });
  };
  let offsetText = h("span", { class: "offset" });
  const connection = h("div", { class: "connection" }, h("p", { class: "muted" }, "Checking…"));
  const form = h("div", {});

  function draw(): void {
    offsetText = h("span", { class: "offset" }, formatOffset(settings.offset_ms));
    form.replaceChildren(
      choiceGroup("Level", "level", LEVELS, settings.level, (level) => void save({ level }), "column"),
      choiceGroup("Help", "help", HELP, settings.help, (help) => void save({ help })),
      choiceGroup("English line", "english", MODES, settings.english_mode, (english_mode) => void save({ english_mode })),
      h(
        "fieldset",
        {},
        h("legend", {}, "Sync offset"),
        h(
          "div",
          { class: "nudges" },
          h("button", { type: "button", onclick: () => nudge(settings.offset_ms - 500) }, "−0.5 s"),
          offsetText,
          h("button", { type: "button", onclick: () => nudge(settings.offset_ms + 500) }, "+0.5 s"),
        ),
        h("button", { type: "button", class: "quiet", onclick: () => nudge(0) }, "Reset offset"),
      ),
    );
  }

  const item = (name: string, ok: boolean, text: string, reason: string | null) =>
    h("div", { class: "health" }, h("p", {}, h("strong", {}, name), h("span", { class: `tag ${ok ? "ok" : "warn"}` }, text)), reason ? h("p", { class: "muted" }, reason) : null);

  const check = async () => {
    try {
      const s: Health = await api.health();
      if (!alive) return;
      // The server runs its checks in the background; ask again until they are done.
      const dictionary = lexiconText(s);
      if (s.lexicon_status === "building") window.setTimeout(() => alive && void check(), 1500);
      connection.replaceChildren(
        item("Dictionary", dictionary.ok, dictionary.tag, dictionary.note),
      );
    } catch (error) {
      if (alive) connection.replaceChildren(h("p", { class: "error" }, errorText(error)));
    }
  };

  const panel = llmPanel({ full: true });
  const jellyfin = jellyfinPanel();
  draw();
  root.replaceChildren(
    h("header", { class: "bar" }, h("h1", {}, "Settings"), h("a", { class: "button quiet", href: "#/" }, "Done")),
    form,
    h("section", {}, h("h2", {}, "Level check"), h("a", { class: "button wide", href: "#/placement" }, "Check my level (40 words)")),
    h("section", {}, h("h2", {}, "Translation"), panel.element),
    h("section", {}, h("h2", {}, "Jellyfin"), jellyfin.element),
    h("section", {}, h("h2", {}, "Connection"), connection),
    h("section", {}, h("h2", {}, "Backup"), h("a", { class: "button wide", href: "/api/export", download: "spanglisher-export.json" }, "Export learner data")),
  );
  void check();
  return () => {
    alive = false;
    panel.stop();
    jellyfin.stop();
  };
}
