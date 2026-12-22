// The "Translation" panel: engine sign-in state, used by onboarding and Settings.
import { api } from "./api.ts";
import { choiceGroup, h } from "./dom.ts";
import { codexView, countdownText, isSignInUrl, llmPollMs } from "./logic.ts";
import { copyButton, livePanel, muted, slot } from "./panel.ts";
import type { Llm, LlmChoice } from "./types.ts";

const CHOICES: { value: LlmChoice; label: string; hint?: string }[] = [
  { value: "auto", label: "Automatic", hint: "Codex, then Claude, then the dictionary" },
  { value: "codex", label: "Codex" },
  { value: "claude", label: "Claude" },
  { value: "dictionary", label: "Dictionary only" },
];

export interface PanelOptions {
  /** Settings shows Claude even when it is not installed, and the engine choice. */
  full: boolean;
  onStatus?: (llm: Llm) => void;
}

export function llmPanel({ full, onStatus }: PanelOptions): { element: HTMLElement; stop: () => void } {
  let confirming = false;
  let deadline = 0;
  let data: Llm | null = null;

  const codex = slot("Codex (ChatGPT)");
  const claude = slot("Claude (optional)");
  const choice = h("div", {});
  let choiceKey = "";
  const countdown = h("p", { class: "muted countdown" });

  const tick = () => {
    countdown.textContent = data?.codex.login?.expires_in_s != null ? countdownText((deadline - performance.now()) / 1000) : "";
  };
  const clock = window.setInterval(tick, 1000);

  const confirm = (value: boolean) => {
    confirming = value;
    panel.redraw();
  };

  const signIn = (label: string) =>
    h("button", { type: "button", class: "primary wide", onclick: () => void panel.act(api.codexLogin) }, label);
  const cancel = () => h("button", { type: "button", class: "wide", onclick: () => void panel.act(api.codexCancel) }, "Cancel");
  const signedIn = () => h("p", {}, h("span", { class: "tag ok" }, "Signed in"));

  function drawCodex(llm: Llm): string {
    const { login, reason } = llm.codex;
    const view = codexView(llm.codex);
    if (view !== "signed-in") confirming = false;
    codex.show(JSON.stringify([view, confirming, reason, login?.code, login?.url, login?.error]), () => {
      if (view === "missing") return [muted(reason || "Not installed on this server.")];
      if (view === "checking") return [muted("Checking…")];
      if (view === "signed-out") return [signIn("Sign in with ChatGPT")];
      if (view === "starting") return [muted("Starting sign-in…"), cancel()];
      if (view === "failed") return [h("p", { class: "error" }, login!.error || "Sign-in failed."), signIn("Try again")];
      if (view === "signed-in") {
        if (!confirming) return [signedIn(), h("button", { type: "button", class: "quiet", onclick: () => confirm(true) }, "Sign out")];
        return [
          signedIn(),
          h("p", {}, "Sign out of ChatGPT on this server?"),
          h(
            "div",
            { class: "row" },
            h("button", { type: "button", onclick: () => confirm(false) }, "Keep signed in"),
            h("button", { type: "button", onclick: () => ((confirming = false), void panel.act(api.codexLogout)) }, "Yes, sign out"),
          ),
        ];
      }
      const code = h("code", { class: "code" }, login!.code!);
      return [
        h("p", {}, "Copy this one-time code, then enter it on the ChatGPT sign-in page."),
        code,
        copyButton(code, "Copy code"),
        isSignInUrl(login!.url)
          ? h("a", { class: "button primary wide", href: login!.url, target: "_blank", rel: "noopener noreferrer" }, "Open ChatGPT sign-in")
          : h("p", { class: "error" }, "No usable sign-in link arrived. Cancel and try again."),
        countdown,
        muted("Only enter this code if you started this sign-in yourself."),
        cancel(),
      ];
    });
    const said = {
      missing: "not installed",
      checking: "",
      "signed-out": "signed out",
      starting: "starting sign-in",
      waiting: "enter the one-time code to sign in",
      failed: `sign-in failed. ${login?.error ?? ""}`,
      "signed-in": "signed in",
    }[view];
    return said && `Codex: ${said}`;
  }

  function drawClaude(llm: Llm): string {
    const { installed, logged_in, checking, command } = llm.claude;
    if (!full && !installed) {
      claude.element.hidden = true;
      return "";
    }
    claude.show(JSON.stringify([installed, logged_in, checking && !logged_in, command]), () => {
      if (logged_in) return [signedIn()];
      if (checking) return [muted("Checking…")];
      if (!installed) return [muted("Optional. Not installed on this server; see README.")];
      // No sign-in button or code field here: Anthropic's terms do not let apps relay its login.
      const block = h("code", {}, command);
      return [
        h("p", {}, "Run this in a terminal on the server and follow its link. This page notices when you are signed in."),
        h("pre", {}, block),
        copyButton(block, "Copy command"),
      ];
    });
    return logged_in ? "Claude: signed in" : "";
  }

  function drawChoice(llm: Llm): void {
    const claudeShown = llm.claude.installed || llm.choice === "claude";
    const key = String(claudeShown);
    if (key !== choiceKey) {
      choiceKey = key;
      const focused = choice.contains(document.activeElement);
      const options = CHOICES.filter((o) => o.value !== "claude" || claudeShown);
      choice.replaceChildren(choiceGroup("Engine", "engine", options, llm.choice, (value) => void panel.act(() => api.saveLlmChoice(value)), "column"));
      if (focused) choice.querySelector<HTMLInputElement>("input:checked")?.focus();
    }
    // Updated in place; this also puts the radio back after a failed save.
    for (const input of choice.querySelectorAll("input")) input.checked = input.value === llm.choice;
  }

  function draw(llm: Llm): string {
    const said = [drawCodex(llm), drawClaude(llm)].filter(Boolean).join(". ");
    if (full) drawChoice(llm);
    return said;
  }

  const panel = livePanel<Llm>(
    {
      get: api.llm,
      pollMs: llmPollMs,
      draw,
      onData: (next) => {
        data = next;
        const left = next.codex.login?.expires_in_s;
        if (left != null) deadline = performance.now() + left * 1000;
        tick();
        onStatus?.(next);
      },
    },
    "llm translation",
    codex.element,
    claude.element,
    choice,
  );

  return {
    element: panel.element,
    stop() {
      clearInterval(clock);
      panel.stop();
    },
  };
}
