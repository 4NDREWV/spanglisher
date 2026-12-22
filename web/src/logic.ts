// Pure logic with no DOM access, so `node --test` can run it.
import type { Cue, Episode, Health, Jellyfin, Llm, Unit } from "./types.ts";

export const SMOOTH_LIMIT_MS = 300;

/** A playback clock driven by a monotonic time source (performance.now()). */
export class Clock {
  private base = 0;
  private at = 0;
  running = false;

  position(now: number): number {
    return this.base + (this.running ? now - this.at : 0);
  }

  set(positionMs: number, running: boolean, now: number): void {
    this.base = positionMs;
    this.at = now;
    this.running = running;
  }

  seek(positionMs: number, now: number): void {
    this.set(positionMs, this.running, now);
  }

  /** Re-anchor on a server report. Small drift is eased in; a larger one is a seek and jumps. */
  sync(targetMs: number, running: boolean, now: number): "jump" | "smooth" {
    const current = this.position(now);
    const error = targetMs - current;
    if (running && this.running && Math.abs(error) < SMOOTH_LIMIT_MS) {
      this.set(current + error * 0.25, true, now);
      return "smooth";
    }
    this.set(targetMs, running, now);
    return "jump";
  }
}

export interface TimeSample {
  offset: number; // server time minus local monotonic time
  rtt: number;
}

/** Keeps recent round trips and trusts the fastest one for the server/phone clock difference. */
export class ServerTime {
  private samples: TimeSample[] = [];

  add(sentAt: number, receivedAt: number, serverMs: number): void {
    this.samples.push({ offset: serverMs - (sentAt + receivedAt) / 2, rtt: receivedAt - sentAt });
    if (this.samples.length > 8) this.samples.shift();
  }

  /** Position now, given that `positionMs` was valid at `serverMs`. */
  project(positionMs: number, serverMs: number, paused: boolean, now: number): number {
    if (paused || !this.samples.length) return positionMs;
    const best = this.samples.reduce((a, b) => (b.rtt <= a.rtt ? b : a));
    return positionMs + (now + best.offset - serverMs);
  }
}

/** Index of the last cue that has started at `ms`, or -1. Cues are sorted by start time. */
export function cueIndexAt(cues: readonly { start_ms: number }[], ms: number): number {
  let lo = 0;
  let hi = cues.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cues[mid]!.start_ms <= ms) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

export const HUES = 6;

export interface Segment {
  text: string;
  unit: Unit | null;
  link: number | null; // 0-based order of the colour link within the line
}

export interface LinkedLine {
  es: Segment[];
  en: Segment[];
}

function validSpan(span: [number, number] | null, length: number): span is [number, number] {
  return !!span && span[0] >= 0 && span[1] <= length && span[0] < span[1];
}

/**
 * Split a cue into Spanish and English segments. Glossed units with a usable English span are
 * numbered in Spanish reading order; overlapping spans keep only the first.
 */
export function linkLine(cue: Cue): LinkedLine {
  // Re-wrap to the phone's width, but keep the break before a second speaker's dash. Offsets stay the same.
  const es = cue.es.replace(/\n(?!\s*[-–—])/g, " ");
  const en = cue.en.replace(/\n(?!\s*[-–—])/g, " ");
  const units = cue.units
    .map((unit) => ({
      unit,
      start: cue.tokens[unit.token_start]?.start ?? -1,
      end: cue.tokens[unit.token_end - 1]?.end ?? -1,
    }))
    .filter((u) => u.start >= 0 && u.end > u.start)
    .sort((a, b) => a.start - b.start);

  const line: LinkedLine = { es: [], en: [] };
  const taken: { start: number; end: number; unit: Unit; link: number }[] = [];
  let cursor = 0;
  for (const { unit, start, end } of units) {
    if (start < cursor) continue;
    let link: number | null = null;
    const span = unit.en_span;
    if (unit.glossed && validSpan(span, en.length) && !taken.some((t) => span[0] < t.end && span[1] > t.start)) {
      link = taken.length;
      taken.push({ start: span[0], end: span[1], unit, link });
    }
    if (start > cursor) line.es.push({ text: es.slice(cursor, start), unit: null, link: null });
    line.es.push({ text: es.slice(start, end), unit, link });
    cursor = end;
  }
  if (cursor < es.length) line.es.push({ text: es.slice(cursor), unit: null, link: null });

  cursor = 0;
  for (const t of taken.sort((a, b) => a.start - b.start)) {
    if (t.start > cursor) line.en.push({ text: en.slice(cursor, t.start), unit: null, link: null });
    line.en.push({ text: en.slice(t.start, t.end), unit: t.unit, link: t.link });
    cursor = t.end;
  }
  if (cursor < en.length) line.en.push({ text: en.slice(cursor), unit: null, link: null });
  return line;
}

/** Progress as 0..1 from a fraction, a percentage or {done, total}; null when unknown. */
export function progressFraction(progress: unknown): number | null {
  let value: number | null = null;
  if (typeof progress === "number") value = progress > 1 ? progress / 100 : progress;
  else if (progress && typeof progress === "object") {
    const { done, total } = progress as { done?: number; total?: number };
    if (typeof done === "number" && typeof total === "number" && total > 0) value = done / total;
  }
  return value === null || Number.isNaN(value) ? null : Math.min(1, Math.max(0, value));
}

export interface Group {
  title: string;
  episodes: Episode[];
}

export function groupEpisodes(episodes: Episode[]): Group[] {
  const sorted = [...episodes].sort(
    (a, b) =>
      (a.series ?? "\uffff").localeCompare(b.series ?? "\uffff") ||
      (a.season ?? 0) - (b.season ?? 0) ||
      (a.episode ?? 0) - (b.episode ?? 0) ||
      a.title.localeCompare(b.title),
  );
  const groups = new Map<string, Episode[]>();
  for (const e of sorted) {
    const title = e.series === null ? "Other videos" : e.season === null ? e.series : `${e.series} · Season ${e.season}`;
    groups.set(title, [...(groups.get(title) ?? []), e]);
  }
  return [...groups].map(([title, list]) => ({ title, episodes: list }));
}

export function formatTime(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function formatOffset(ms: number): string {
  return `${ms > 0 ? "+" : ms < 0 ? "−" : ""}${(Math.abs(ms) / 1000).toFixed(1)} s`;
}

const POS: Record<string, string> = {
  NOUN: "noun", VERB: "verb", AUX: "helper verb", ADJ: "adjective", ADV: "adverb", PRON: "pronoun",
  DET: "determiner", ADP: "preposition", CCONJ: "conjunction", SCONJ: "conjunction", PROPN: "name",
  NUM: "number", X: "word", INTJ: "exclamation", PART: "particle", PHRASE: "phrase",
};

export function plainPos(pos: string): string {
  return POS[pos.toUpperCase()] ?? pos.toLowerCase();
}

export type CodexView = "missing" | "checking" | "signed-out" | "starting" | "waiting" | "failed" | "signed-in";

/** Which Codex state the sign-in panel shows. A running login wins over everything else. */
export function codexView(codex: Llm["codex"]): CodexView {
  const login = codex.login;
  if (login?.state === "waiting" && login.code) return "waiting";
  if (login?.state === "starting" || login?.state === "waiting") return "starting";
  if (codex.logged_in) return "signed-in";
  // A finished login can be ahead of the server's status check.
  if (codex.checking || login?.state === "done") return "checking";
  if (!codex.installed) return "missing";
  return login?.state === "failed" ? "failed" : "signed-out";
}

/** How long until the next GET /api/llm, or null when nothing can change. */
export function llmPollMs(llm: Llm): number | null {
  const view = codexView(llm.codex);
  if (view === "starting" || view === "waiting" || view === "checking" || llm.codex.checking || llm.claude.checking) return 2000;
  // The Claude command is on screen: the user signs in from a terminal.
  return llm.claude.installed && !llm.claude.logged_in ? 5000 : null;
}

/** True when the episode list should say that no engine is signed in. */
export function noEngine(llm: Llm): boolean {
  return llm.choice !== "dictionary" && !llm.codex.logged_in && !llm.claude.logged_in && !llm.codex.checking && !llm.claude.checking;
}

/** Only OpenAI's own sign-in page is ever linked. */
export function isSignInUrl(url: string | null): url is string {
  if (!url) return false;
  try {
    const u = new URL(url);
    return u.protocol === "https:" && u.host === "auth.openai.com" && !u.username && !u.password;
  } catch {
    return false;
  }
}

export function countdownText(seconds: number): string {
  return seconds > 0 ? `The code expires in ${formatTime(Math.ceil(seconds) * 1000)}` : "The code has expired.";
}

/** How to show the state of the dictionary, which the server builds by itself on its first start. */
export function lexiconText(health: Pick<Health, "lexicon" | "lexicon_status" | "lexicon_error">): { ok: boolean; tag: string; note: string | null } {
  const status = health.lexicon_status ?? (health.lexicon ? "ready" : "missing");
  if (status === "ready") return { ok: true, tag: "Loaded", note: null };
  if (status === "building") return { ok: false, tag: "Being built", note: "The dictionary is being built. This takes a few minutes; you can analyze episodes after that." };
  if (status === "failed") return { ok: false, tag: "Failed", note: `The dictionary could not be built: ${health.lexicon_error ?? "see the server log"}` };
  return { ok: false, tag: "Missing", note: "The dictionary is missing on the server." };
}

export type JellyfinView = "setup" | "starting" | "waiting" | "checking" | "connected" | "failed";

/** Which state the Jellyfin panel shows. A running pairing wins over everything else. */
export function jellyfinView(j: Jellyfin): JellyfinView {
  const pairing = j.pairing;
  if (pairing?.state === "waiting") return pairing.code ? "waiting" : "starting";
  if (j.connected) return "connected";
  // A saved connection being tried, or a finished pairing the server has not taken up yet.
  if (j.configured ? j.checking : pairing?.state === "done") return "checking";
  return pairing?.state === "failed" ? "failed" : "setup";
}

export function jellyfinPollMs(j: Jellyfin): number | null {
  const view = jellyfinView(j);
  return j.checking || view === "starting" || view === "waiting" || view === "checking" ? 2000 : null;
}
