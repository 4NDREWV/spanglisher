// What the sign-in panels share: copying, parts that survive polling, and the polling itself.
import { errorText } from "./api.ts";
import { h, toast } from "./dom.ts";

async function copy(source: HTMLElement): Promise<void> {
  try {
    await navigator.clipboard.writeText(source.textContent ?? "");
    toast("Copied");
    return;
  } catch {
    // No clipboard on plain http: select the text and copy the selection.
  }
  const range = document.createRange();
  range.selectNodeContents(source);
  const selection = getSelection()!;
  selection.removeAllRanges();
  selection.addRange(range);
  toast(document.execCommand("copy") ? "Copied" : "Couldn't copy. Select the text and copy it by hand.");
}

export const copyButton = (source: HTMLElement, label: string) =>
  h("button", { type: "button", class: "wide", onclick: () => void copy(source) }, label);

export const muted = (text: string) => h("p", { class: "muted" }, text);

/** A part of a panel that is redrawn only when its key changes, so polling keeps focus and selection. */
export function slot(title: string | null): { element: HTMLElement; show: (key: string, content: () => (Node | null)[]) => void } {
  const heading = title === null ? null : h("h3", { tabindex: -1 }, title);
  const body = h("div", { tabindex: -1 });
  const element = h("div", { class: "engine", hidden: true }, heading, body);
  let shown = "";
  return {
    element,
    show(key, content) {
      if (key === shown) return;
      shown = key;
      const active = document.activeElement as HTMLElement | null;
      const focused = body.contains(active);
      body.replaceChildren(...content().filter((node) => node !== null));
      element.hidden = false;
      // A field that is kept across redraws takes the focus back.
      if (focused) (body.contains(active) ? active! : (body.querySelector<HTMLElement>("button, a") ?? heading ?? body)).focus();
    },
  };
}

export interface LiveOptions<T> {
  get: () => Promise<T>;
  /** How long until the next request, or null when nothing can change. */
  pollMs: (data: T) => number | null;
  /** Draws the data and returns what to announce when it changes. */
  draw: (data: T) => string;
  /** Called for each answer from the server. */
  onData?: (data: T) => void;
}

/** A panel that follows one resource on the server until it is stopped. */
export function livePanel<T>({ get, pollMs, draw, onData }: LiveOptions<T>, className: string, ...parts: HTMLElement[]) {
  let alive = true;
  let timer = 0;
  let turn = 0;
  let busy = false;
  let data: T | null = null;
  let spoken: string | null = null;

  const live = h("p", { class: "sr-only", "aria-live": "polite" });
  const problem = h("p", { class: "error", role: "alert", hidden: true });
  const loading = muted("Checking…");
  const element = h("div", { class: className }, live, loading, problem, ...parts);

  const redraw = () => {
    if (data === null) return;
    const said = draw(data);
    // Announce changes only, not what was there when the screen opened.
    if (spoken !== null && said !== spoken) live.textContent = said;
    spoken = said;
  };

  const schedule = (ms: number | null) => {
    clearTimeout(timer);
    if (alive && ms !== null) timer = window.setTimeout(() => void load(), ms);
  };

  const apply = (next: T) => {
    data = next;
    loading.hidden = true;
    problem.hidden = true;
    onData?.(next);
    redraw();
    schedule(pollMs(next));
  };

  // A new turn drops the answer to any older request, so it cannot undo what the user just did.
  const load = async () => {
    const mine = ++turn;
    clearTimeout(timer);
    try {
      const next = await get();
      if (alive && mine === turn) apply(next);
    } catch (error) {
      if (!alive || mine !== turn) return;
      loading.hidden = true;
      problem.textContent = `${errorText(error)} Trying again…`;
      problem.hidden = false;
      schedule(5000);
    }
  };

  const act = async (request: () => Promise<T>, failed: (message: string) => void = toast) => {
    // Dropped while another request runs: put the controls back to what the server last said.
    if (busy) return redraw();
    busy = true;
    const mine = ++turn;
    clearTimeout(timer);
    try {
      const next = await request();
      if (alive && mine === turn) apply(next);
    } catch (error) {
      if (!alive) return;
      failed(errorText(error));
      void load();
    } finally {
      busy = false;
    }
  };

  // The user comes back from another tab.
  const onVisible = () => {
    if (!document.hidden && !busy) void load();
  };
  document.addEventListener("visibilitychange", onVisible);
  void load();

  return {
    element,
    act,
    redraw,
    stop() {
      alive = false;
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisible);
    },
  };
}
