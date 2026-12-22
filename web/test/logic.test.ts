import { test } from "node:test";
import assert from "node:assert/strict";
import { Clock, ServerTime, cueIndexAt, codexView, countdownText, formatOffset, formatTime, isSignInUrl, jellyfinPollMs, jellyfinView, lexiconText, llmPollMs, noEngine, groupEpisodes, linkLine, progressFraction } from "../src/logic.ts";
import type { Cue, Episode, Jellyfin, Llm, LoginState, Unit } from "../src/types.ts";

test("clock runs only while playing", () => {
  const c = new Clock();
  c.set(1000, false, 0);
  assert.equal(c.position(500), 1000);
  c.set(1000, true, 500);
  assert.equal(c.position(700), 1200);
});

test("clock eases small drift and jumps on seek or pause", () => {
  const c = new Clock();
  c.set(0, true, 0);
  assert.equal(c.sync(1200, true, 1000), "smooth");
  assert.equal(c.position(1000), 1050);
  assert.equal(c.sync(60000, true, 2000), "jump");
  assert.equal(c.position(2000), 60000);
  assert.equal(c.sync(60100, false, 2100), "jump");
  assert.equal(c.position(9000), 60100);
});

test("server time uses the request midpoint of the fastest round trip", () => {
  const t = new ServerTime();
  t.add(1000, 1100, 501050); // offset 500000
  t.add(2000, 2900, 502100); // slow and skewed, ignored
  assert.equal(t.project(10000, 503000, false, 3200), 10200);
  assert.equal(t.project(10000, 503000, true, 3200), 10000);
});

test("cueIndexAt returns the last started cue", () => {
  const cues = [{ start_ms: 1000 }, { start_ms: 3000 }];
  assert.deepEqual([0, 1000, 2999, 3000, 9999].map((ms) => cueIndexAt(cues, ms)), [-1, 0, 0, 1, 1]);
});

function unit(i: number, j: number, glossed: boolean, en_span: [number, number] | null): Unit {
  return { id: `1:${i}-${j}`, cue_id: 1, token_start: i, token_end: j, surface: "", key: "", en_span, glossed, shown_gloss: "g", infinitive: "", p_known: 0 };
}

test("linkLine numbers linked units in Spanish order and drops bad spans", () => {
  const es = "Deja el\npaquete ya";
  const tokens = [...es.matchAll(/\S+/g)].map((m, i) => ({ i, text: m[0], start: m.index, end: m.index + m[0].length, is_word: true }));
  const cue: Cue = {
    id: 1, start_ms: 0, end_ms: 1, es, en: "Leave the package now", tokens,
    units: [unit(2, 3, true, [10, 17]), unit(0, 1, true, [0, 5]), unit(1, 2, false, [6, 9]), unit(3, 4, true, [15, 99])],
  };
  const line = linkLine(cue);
  assert.equal(line.es.map((s) => s.text).join(""), "Deja el paquete ya");
  assert.deepEqual(line.es.filter((s) => s.unit).map((s) => [s.text, s.link]), [["Deja", 0], ["el", null], ["paquete", 1], ["ya", null]]);
  assert.deepEqual(line.en.filter((s) => s.unit).map((s) => [s.text, s.link]), [["Leave", 0], ["package", 1]]);
  assert.equal(line.en.map((s) => s.text).join(""), cue.en);
});

test("linkLine keeps phrases whole", () => {
  const cue: Cue = {
    id: 1, start_ms: 0, end_ms: 1, es: "Me di cuenta", en: "",
    tokens: [{ i: 0, text: "Me", start: 0, end: 2, is_word: true }, { i: 1, text: "di", start: 3, end: 5, is_word: true }, { i: 2, text: "cuenta", start: 6, end: 12, is_word: true }],
    units: [unit(0, 3, true, null)],
  };
  assert.deepEqual(linkLine(cue).es.map((s) => [s.text, s.link]), [["Me di cuenta", null]]);
});

test("linkLine keeps the break between two speakers only", () => {
  const cue: Cue = { id: 1, start_ms: 0, end_ms: 1, es: "- Hola\nque tal\n- Bien", en: "", tokens: [], units: [] };
  assert.deepEqual(linkLine(cue).es.map((s) => s.text), ["- Hola que tal\n- Bien"]);
});

test("progress accepts a fraction, a percentage or done/total", () => {
  assert.deepEqual([0.5, 50, { done: 1, total: 4 }, null, { done: 0, total: 0 }].map(progressFraction), [0.5, 0.5, 0.25, null, null]);
});

test("episodes group by series and season", () => {
  const e = (id: string, series: string | null, season: number | null, episode: number | null) => ({ id, title: id, series, season, episode }) as Episode;
  const groups = groupEpisodes([e("x", null, null, null), e("b", "S", 1, 2), e("c", "S", 2, 1), e("a", "S", 1, 1)]);
  assert.deepEqual(groups.map((g) => [g.title, g.episodes.map((x) => x.id)]), [["S · Season 1", ["a", "b"]], ["S · Season 2", ["c"]], ["Other videos", ["x"]]]);
});

test("time formatting", () => {
  assert.equal(formatTime(3_723_000), "1:02:03");
  assert.equal(formatTime(-5), "0:00");
  assert.equal(formatOffset(-500), "−0.5 s");
});

function llm(codex: Partial<Llm["codex"]> = {}, claude: Partial<Llm["claude"]> = {}, choice: Llm["choice"] = "auto"): Llm {
  const engine = { installed: true, logged_in: false, checking: false, reason: null };
  return { choice, active: null, codex: { ...engine, login: null, ...codex }, claude: { ...engine, installed: false, command: "c", ...claude } };
}

const login = (state: LoginState["state"], code: string | null = null): LoginState => ({ state, code, url: null, expires_in_s: null, error: null });

test("codexView picks the sign-in state", () => {
  const view = (c: Partial<Llm["codex"]>) => codexView(llm(c).codex);
  assert.equal(view({}), "signed-out");
  assert.equal(view({ installed: false }), "missing");
  assert.equal(view({ checking: true }), "checking");
  assert.equal(view({ logged_in: true, checking: true }), "signed-in");
  assert.equal(view({ login: login("starting") }), "starting");
  assert.equal(view({ login: login("waiting") }), "starting");
  assert.equal(view({ login: login("waiting", "AB-12"), checking: true }), "waiting");
  assert.equal(view({ login: login("failed") }), "failed");
  assert.equal(view({ login: login("done") }), "checking");
  assert.equal(view({ login: login("done"), logged_in: true }), "signed-in");
});

test("llmPollMs polls only while something can change", () => {
  assert.equal(llmPollMs(llm()), null);
  assert.equal(llmPollMs(llm({ login: login("waiting", "AB-12") })), 2000);
  assert.equal(llmPollMs(llm({}, { checking: true })), 2000);
  assert.equal(llmPollMs(llm({}, { installed: true })), 5000);
  assert.equal(llmPollMs(llm({}, { installed: true, logged_in: true })), null);
});

test("noEngine only when nothing is signed in, checked and wanted", () => {
  assert.ok(noEngine(llm()));
  assert.ok(!noEngine(llm({ logged_in: true })));
  assert.ok(!noEngine(llm({}, { logged_in: true })));
  assert.ok(!noEngine(llm({ checking: true })));
  assert.ok(!noEngine(llm({}, {}, "dictionary")));
});

test("isSignInUrl accepts only https on auth.openai.com", () => {
  assert.ok(isSignInUrl("https://auth.openai.com/codex/device"));
  for (const url of [null, "", "nonsense", "http://auth.openai.com/x", "javascript:alert(1)", "https://auth.openai.com.evil.example/x", "https://evil.example/auth.openai.com", "https://auth.openai.com@evil.example/", "https://auth.openai.com:8443/x"])
    assert.ok(!isSignInUrl(url), String(url));
});

test("countdownText counts down and expires", () => {
  assert.equal(countdownText(899.2), "The code expires in 15:00");
  assert.equal(countdownText(61), "The code expires in 1:01");
  assert.equal(countdownText(0), "The code has expired.");
});

test("dictionary state", () => {
  assert.equal(lexiconText({ lexicon: true }).ok, true);
  assert.equal(lexiconText({ lexicon: false }).tag, "Missing");
  assert.equal(lexiconText({ lexicon: false, lexicon_status: "building", lexicon_error: null }).tag, "Being built");
  assert.match(lexiconText({ lexicon: false, lexicon_status: "failed", lexicon_error: "no connection" }).note!, /no connection/);
});

function jellyfin(over: Partial<Jellyfin> = {}): Jellyfin {
  return { configured: false, connected: false, checking: false, reason: null, url: "http://localhost:8096", user: null, users: [], source: null, media: { ok: null, detail: null }, pairing: null, ...over };
}

test("jellyfinView picks the panel state", () => {
  const pairing = (state: "waiting" | "done" | "failed", code: string | null = null) => ({ state, code, error: null });
  assert.equal(jellyfinView(jellyfin()), "setup");
  assert.equal(jellyfinView(jellyfin({ checking: true })), "setup");
  assert.equal(jellyfinView(jellyfin({ configured: true, checking: true })), "checking");
  assert.equal(jellyfinView(jellyfin({ configured: true })), "setup");
  assert.equal(jellyfinView(jellyfin({ connected: true, checking: true })), "connected");
  assert.equal(jellyfinView(jellyfin({ pairing: pairing("waiting") })), "starting");
  assert.equal(jellyfinView(jellyfin({ connected: true, pairing: pairing("waiting", "123456") })), "waiting");
  assert.equal(jellyfinView(jellyfin({ pairing: pairing("done") })), "checking");
  assert.equal(jellyfinView(jellyfin({ connected: true, pairing: pairing("done") })), "connected");
  assert.equal(jellyfinView(jellyfin({ pairing: pairing("failed") })), "failed");
});

test("jellyfinPollMs polls only while something can change", () => {
  assert.equal(jellyfinPollMs(jellyfin()), null);
  assert.equal(jellyfinPollMs(jellyfin({ connected: true })), null);
  assert.equal(jellyfinPollMs(jellyfin({ checking: true })), 2000);
  assert.equal(jellyfinPollMs(jellyfin({ pairing: { state: "waiting", code: "1", error: null } })), 2000);
});
