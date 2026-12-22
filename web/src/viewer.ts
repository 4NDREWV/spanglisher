import { ApiError, api, errorText } from "./api.ts";
import { h, toast } from "./dom.ts";
import { renderLine } from "./line.ts";
import { Clock, ServerTime, cueIndexAt, formatOffset, formatTime } from "./logic.ts";
import { closeSheet, openWord } from "./sheet.ts";
import type { Cue, Playback, Settings, Unit, View } from "./types.ts";
import { keepScreenOn, releaseScreen } from "./wake.ts";

const POLL_MS = 1000;
const HIDDEN_POLL_MS = 5000;
const COMMAND_HOLD_MS = 1500; // Jellyfin reports a command late; ignore polls briefly so the clock does not bounce.
const LOST_AFTER_MS = 5000;

export function viewerScreen(root: HTMLElement, id: string, settings: Settings): () => void {
  const clock = new Clock();
  const serverTime = new ServerTime();
  const revealed = new Set<number>();
  let view: View | null = null;
  let alive = true;
  let offset = settings.offset_ms;
  let tab: "live" | "lines" = "live";
  let following = false; // the clock is driven by the TV
  let canControl = false;
  let lastSeenTv = 0;
  let started = false;
  let failures = 0;
  let holdUntil = 0;
  let pollTimer = 0;
  let ticker = 0;
  let offsetTimer = 0;
  let drawn = "";
  let listCurrent = -1;
  let autoFollow = true;
  let screenOn = false;

  // Static structure; only the contents change, so nothing jumps.
  const heading = h("h1", {}, "Loading…");
  const liveTab = h("button", { type: "button", onclick: () => showTab("live") }, "Live");
  const linesTab = h("button", { type: "button", onclick: () => showTab("lines") }, "Lines");
  const status = h("p", { class: "status", role: "status" });
  const time = h("span", { class: "time" }, "0:00");
  const warmup = h("div", {});
  const warnings = h("div", {});
  const previous = h("div", { class: "previous" });
  const current = h("div", { class: "current" });
  const stage = h("div", { class: "stage" }, previous, current);
  const transcript = h("ol", { class: "transcript" });
  const backToNow = h("button", { type: "button", class: "primary back-now", hidden: true, onclick: () => follow() }, "Back to now");
  const again = h("button", { type: "button", class: "quiet again", onclick: () => void analyzeAgain() }, "Analyze this episode again");
  const lines = h("div", { class: "lines", hidden: true }, transcript, again, backToNow);
  const back = h("button", { type: "button", "aria-label": "Back 10 seconds", onclick: () => jumpBy(-10000) }, "−10 s");
  const play = h("button", { type: "button", class: "primary play", onclick: () => togglePlay() }, "Start");
  const forward = h("button", { type: "button", "aria-label": "Forward 10 seconds", onclick: () => jumpBy(10000) }, "+10 s");
  const transport = h("div", { class: "transport" }, back, play, forward);
  const offsetText = h("span", { class: "offset" });
  const nudges = h(
    "div",
    { class: "nudges" },
    h("button", { type: "button", "aria-label": "Subtitles half a second earlier in the show", onclick: () => nudge(-500) }, "−0.5 s"),
    offsetText,
    h("button", { type: "button", "aria-label": "Subtitles half a second later in the show", onclick: () => nudge(500) }, "+0.5 s"),
  );
  const wakeButton = h("button", { type: "button", class: "toggle", "aria-pressed": "false", onclick: () => void toggleWake() }, "Keep screen on");
  const finish = h("a", { class: "button finish", href: `#/quiz/${encodeURIComponent(id)}/post` }, "Finish and quiz");
  const controls = h("div", { class: "controls" }, transport, nudges, h("div", { class: "row" }, wakeButton, finish));

  root.replaceChildren(
    h(
      "div",
      { class: "viewer" },
      h(
        "header",
        { class: "bar" },
        h("a", { class: "button quiet", href: "#/", "aria-label": "Back to episodes" }, "‹"),
        heading,
        h("div", { class: "tabs" }, liveTab, linesTab),
      ),
      h("div", { class: "substatus" }, status, time),
      h("div", { class: "notices" }, warnings, warmup),
      stage,
      lines,
      controls,
    ),
  );

  // --- clock and commands -------------------------------------------------

  const shownMs = () => clock.position(performance.now()) + offset;
  const controlsTv = () => following && canControl;

  async function command(name: "play" | "pause" | "seek", positionMs?: number): Promise<void> {
    const now = performance.now();
    holdUntil = now + COMMAND_HOLD_MS;
    if (name === "seek") clock.seek(positionMs!, now);
    else clock.set(clock.position(now), name === "play", now);
    tick();
    try {
      await api.command(name, positionMs === undefined ? undefined : Math.round(positionMs));
    } catch (error) {
      holdUntil = 0; // the next poll restores the true state
      toast(error instanceof ApiError && error.status === 409 ? error.message : `TV command failed. ${errorText(error)}`);
    }
  }

  function togglePlay(): void {
    const now = performance.now();
    if (controlsTv()) void command(clock.running ? "pause" : "play");
    else {
      clock.set(clock.position(now), !clock.running, now);
      started = true;
      tick();
    }
  }

  function seekTo(clockMs: number): void {
    if (controlsTv()) void command("seek", Math.max(0, clockMs));
    else if (following) toast("Seek on the TV. This player does not accept remote control.");
    else {
      clock.seek(clockMs, performance.now());
      tick();
    }
  }

  function jumpBy(delta: number): void {
    seekTo(Math.max(0, clock.position(performance.now()) + delta));
  }

  function jumpToCue(cue: Cue): void {
    if (!following && !started) {
      started = true;
      clock.set(clock.position(performance.now()), true, performance.now());
    }
    seekTo(cue.start_ms - offset);
    follow();
  }

  function saveOffset(): void {
    clearTimeout(offsetTimer);
    offsetTimer = 0;
    api.saveSettings({ offset_ms: offset }).catch((error) => toast(`Offset not saved. ${errorText(error)}`));
  }

  function nudge(delta: number): void {
    offset += delta;
    settings.offset_ms = offset;
    clearTimeout(offsetTimer);
    offsetTimer = window.setTimeout(saveOffset, 600);
    tick();
  }

  // --- polling ------------------------------------------------------------

  async function poll(): Promise<void> {
    clearTimeout(pollTimer);
    const sent = performance.now();
    try {
      const p = await api.playback();
      if (!alive) return;
      failures = 0;
      apply(p, sent, performance.now());
    } catch {
      if (!alive) return;
      failures++;
    }
    tick();
    const wait = failures ? Math.min(10000, POLL_MS * 2 ** (failures - 1)) : POLL_MS;
    clearTimeout(pollTimer);
    pollTimer = window.setTimeout(poll, document.hidden ? Math.max(wait, HIDDEN_POLL_MS) : wait);
  }

  function apply(p: Playback, sent: number, received: number): void {
    serverTime.add(sent, received, p.server_time_ms);
    if (p.connected && p.episode_id === id && p.position_ms !== null) {
      const fresh = !following;
      following = true;
      started = true;
      canControl = p.can_control;
      lastSeenTv = received;
      if (received < holdUntil) return;
      const target = serverTime.project(p.position_ms, p.server_time_ms, p.paused, received);
      if (fresh) clock.set(target, !p.paused, received);
      else clock.sync(target, !p.paused, received);
    } else if (following && received - lastSeenTv > LOST_AFTER_MS) {
      following = false; // carry on with the phone's own clock
    }
  }

  // --- drawing ------------------------------------------------------------

  const word = (unit: Unit) => void openWord(id, unit, () => void refresh());

  function line(cue: Cue, redraw: () => void): HTMLElement {
    const mode = settings.english_mode;
    return renderLine(cue, {
      showEnglish: mode === "always" || (mode === "tap" && revealed.has(cue.id)),
      reveal:
        mode === "tap"
          ? () => {
              revealed.add(cue.id);
              redraw();
            }
          : undefined,
      onWord: word,
    });
  }

  const redrawAll = () => {
    drawn = "";
    drawTranscript();
    tick();
  };

  function drawStage(index: number, between: boolean): void {
    const cues = view!.cues;
    const cue = cues[index];
    previous.replaceChildren(...cues.slice(Math.max(0, index - 2), Math.max(0, index)).map((c) => line(c, redrawAll)));
    current.classList.toggle("between", between);
    if (cue) current.replaceChildren(line(cue, redrawAll));
    else {
      current.replaceChildren(
        h(
          "div",
          { class: "intro" },
          h("p", {}, following ? "Waiting for the first line…" : clock.running ? "The first line is coming up…" : "Press Start when the episode begins."),
          view!.forecast?.text ? h("p", { class: "muted" }, view!.forecast.text) : null,
        ),
      );
    }
    current.scrollTop = 0;
  }

  function drawTranscript(): void {
    if (!view) return;
    const top = lines.scrollTop;
    transcript.replaceChildren(
      ...view.cues.map((cue) =>
        h(
          "li",
          {
            // Tapping anywhere but a word or button jumps to the line.
            onclick: (event: Event) => {
              if (!(event.target as Element).closest("button")) jumpToCue(cue);
            },
          },
          h("button", { type: "button", class: "jump", "aria-label": `Jump to ${formatTime(cue.start_ms)}`, onclick: () => jumpToCue(cue) }, formatTime(cue.start_ms)),
          line(cue, redrawAll),
        ),
      ),
    );
    lines.scrollTop = top;
    listCurrent = -1;
  }

  function scrollToCurrent(smooth: boolean): void {
    const item = transcript.children[Math.max(0, listCurrent)] as HTMLElement | undefined;
    if (!item) return;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    lines.scrollTo({ top: item.offsetTop - lines.clientHeight / 3, behavior: smooth && !reduced ? "smooth" : "auto" });
  }

  function follow(): void {
    autoFollow = true;
    backToNow.hidden = true;
    scrollToCurrent(false);
  }

  function userScrolled(): void {
    autoFollow = false;
    backToNow.hidden = false;
  }
  lines.addEventListener("wheel", userScrolled, { passive: true });
  lines.addEventListener("touchmove", userScrolled, { passive: true });
  lines.addEventListener("pointerdown", (e) => {
    if (e.target === lines) userScrolled(); // scrollbar drag
  });

  function showTab(next: "live" | "lines"): void {
    tab = next;
    stage.hidden = tab !== "live";
    lines.hidden = tab !== "lines";
    liveTab.setAttribute("aria-pressed", String(tab === "live"));
    linesTab.setAttribute("aria-pressed", String(tab === "lines"));
    if (tab === "lines") follow();
  }

  function setText(el: HTMLElement, text: string): void {
    if (el.textContent !== text) el.textContent = text;
  }

  function tick(): void {
    if (!view) return;
    const ms = shownMs();
    const index = cueIndexAt(view.cues, ms);
    const between = index >= 0 && ms > view.cues[index]!.end_ms;
    const key = `${index}:${between}:${following}:${clock.running}`;
    if (key !== drawn) {
      drawn = key;
      drawStage(index, between);
    }
    if (index !== listCurrent) {
      transcript.children[listCurrent]?.removeAttribute("aria-current");
      transcript.children[index]?.setAttribute("aria-current", "true");
      listCurrent = index;
      if (tab === "lines" && autoFollow) scrollToCurrent(true);
    }

    setText(time, formatTime(ms));
    setText(offsetText, `Sync ${formatOffset(offset)}`);
    setText(play, clock.running ? "Pause" : started ? "Play" : "Start");
    transport.hidden = following && !canControl;
    const reconnecting = failures >= 2;
    status.classList.toggle("warn", reconnecting);
    setText(
      status,
      reconnecting
        ? "Reconnecting… the clock keeps running"
        : following
          ? canControl
            ? "Synced with TV"
            : "Synced with TV. Use the TV remote."
          : "Phone clock (TV not connected)",
    );
    const last = view.cues[view.cues.length - 1];
    finish.classList.toggle("primary", !!last && ms > last.end_ms);
  }

  async function toggleWake(): Promise<void> {
    if (screenOn) {
      releaseScreen();
      screenOn = false;
    } else {
      screenOn = await keepScreenOn();
      if (!alive) return releaseScreen();
      if (!screenOn) toast("This browser can't keep the screen on. Change the auto-lock setting on your phone.");
    }
    wakeButton.setAttribute("aria-pressed", String(screenOn));
    wakeButton.textContent = screenOn ? "Screen stays on" : "Keep screen on";
  }

  // --- loading ------------------------------------------------------------

  async function analyzeAgain(): Promise<void> {
    again.disabled = true;
    try {
      await api.ingest(id, true);
      if (alive) location.hash = "#/";
    } catch (error) {
      again.disabled = false;
      toast(errorText(error));
    }
  }

  // Analysis warnings are shown until dismissed, then not again unless they change.
  function showWarnings(list: string[]): void {
    const key = `warnings:${id}`;
    const text = JSON.stringify(list);
    if (!list.length || localStorage.getItem(key) === text) return;
    const dismiss = () => {
      localStorage.setItem(key, text);
      warnings.replaceChildren();
    };
    warnings.replaceChildren(
      h(
        "div",
        { class: "notice" },
        h("div", {}, list.map((w) => h("p", {}, w))),
        h("button", { type: "button", class: "quiet", onclick: dismiss }, "Dismiss"),
      ),
    );
  }

  async function refresh(): Promise<void> {
    const next = await api.view(id).catch(() => null);
    if (!next || !alive) return;
    view = next;
    redrawAll();
  }

  async function offerWarmup(): Promise<void> {
    const key = `warmup:${id}`;
    if (sessionStorage.getItem(key)) return;
    const quiz = await api.quiz(id, "warmup").catch(() => null);
    if (!alive || !quiz?.items.length) return;
    const dismiss = () => {
      sessionStorage.setItem(key, "1");
      warmup.replaceChildren();
    };
    warmup.replaceChildren(
      h(
        "div",
        { class: "warmup" },
        h("span", {}, `Quick warm-up: ${quiz.items.length} words`),
        h("a", { class: "button primary", href: `#/quiz/${encodeURIComponent(id)}/warmup`, onclick: dismiss }, "Start"),
        h("button", { type: "button", class: "quiet", onclick: dismiss }, "Skip"),
      ),
    );
  }

  async function load(): Promise<void> {
    try {
      const next = await api.view(id);
      if (!alive) return;
      view = next;
      heading.textContent = next.episode.title;
      drawTranscript();
      showWarnings(next.analysis?.warnings ?? []);
      void poll();
      ticker = window.setInterval(tick, 100);
      void offerWarmup();
    } catch (error) {
      if (!alive) return;
      heading.textContent = "Episode";
      current.replaceChildren(
        h(
          "div",
          { class: "intro" },
          h("p", { class: "error" }, errorText(error)),
          h("button", { type: "button", onclick: () => void load() }, "Try again"),
        ),
      );
    }
  }

  const onVisible = () => {
    if (!document.hidden && view) void poll();
  };
  document.addEventListener("visibilitychange", onVisible);
  showTab("live");
  void load();

  return () => {
    alive = false;
    clearTimeout(pollTimer);
    clearInterval(ticker);
    if (offsetTimer) saveOffset();
    document.removeEventListener("visibilitychange", onVisible);
    closeSheet();
    releaseScreen();
  };
}
