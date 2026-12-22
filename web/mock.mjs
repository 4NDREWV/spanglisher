// Stand-alone mock of the whole HTTP API plus the built client. No dependencies.
// PORT (8765), MOCK_TV=on|off|nocontrol. POST /mock changes the simulation at run time.
// Jellyfin: {jellyfin: {connected, source, media_ok, pair_s, pair_fail}}.
// Sign-in: {login_s, login_fail, codex: {installed, logged_in}, claude: {installed, logged_in}}.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const DIST = fileURLToPath(new URL("../spanglisher/web/dist/", import.meta.url));
const PORT = Number(process.env.PORT ?? 8765);

// [es, en, units]; a unit is [spanish, english | null, gloss, lemma, pos, infinitive]
const SCRIPT = [
  ["¿Habéis visto el paquete\nque dejé en la esquina?", "Have you seen the package\nI left on the corner?", [["paquete", "package", "package", "paquete", "NOUN"], ["esquina", "corner", "corner", "esquina", "NOUN"]]],
  ["No me di cuenta de nada.", "I didn't notice anything.", [["me di cuenta", "notice", "noticed", "darse cuenta", "PHRASE", "DARSE CUENTA"]]],
  ["Vosotros siempre estáis en las nubes.", "You lot always have your heads in the clouds.", [["estáis en las nubes", null, "are daydreaming", "estar en las nubes", "PHRASE"]]],
  ["Venga, tío, no te enfades.", "Come on, mate, don't get angry.", [["tío", "mate", "mate", "tío", "NOUN"], ["te enfades", "get angry", "get angry", "enfadarse", "VERB", "ENFADARSE"]]],
  ["Si hubiera sabido la verdad,\nos lo habría contado.", "If I had known the truth,\nI would have told you.", [["hubiera", null, "", "haber", "AUX", "HABER"], ["habría contado", "would have told", "would have told", "contar", "VERB", "CONTAR"]]],
  ["El alquiler vence mañana.", "The rent is due tomorrow.", [["alquiler", "rent", "rent", "alquiler", "NOUN"], ["vence", "is due", "is due", "vencer", "VERB"]]],
  ["Echo de menos aquellos veranos.", "I miss those summers.", [["Echo de menos", "miss", "I miss", "echar de menos", "PHRASE", "ECHAR DE MENOS"]]],
  ["Está embarazada de seis meses.", "She is six months pregnant.", [["embarazada", "pregnant", "pregnant", "embarazada", "ADJ"]]],
  ["¡Menudo lío habéis montado!", "What a mess you've made!", [["lío", "mess", "mess", "lío", "NOUN"], ["habéis montado", "you've made", "you've caused", "montar", "VERB"]]],
  ["Mis vecinos madrugan muchísimo.", "My neighbours get up really early.", [["madrugan", "get up really early", "get up early", "madrugar", "VERB"]]],
  ["Por lo menos podrías disculparte.", "You could at least apologise.", [["Por lo menos", "at least", "at least", "por lo menos", "PHRASE"], ["disculparte", "apologise", "apologise", "disculparse", "VERB", "DISCULPARSE"]]],
  ["Nos vemos en la azotea.", "See you on the rooftop.", [["azotea", "rooftop", "rooftop", "azotea", "NOUN"]]],
];

const words = new Map();

function makeCue([es, en, specs], index, translated) {
  const id = index + 1;
  const tokens = [...es.matchAll(/[\p{L}\p{M}]+|[^\s\p{L}\p{M}]/gu)].map((m, i) => ({
    i, text: m[0], start: m.index, end: m.index + m[0].length, lemma: m[0].toLowerCase(), pos: "X", is_word: /\p{L}/u.test(m[0]),
  }));
  const english = translated ? en : "";
  const units = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (!t.is_word) continue;
    const spec = specs.find((s) => es.indexOf(s[0]) === t.start);
    let end = i + 1;
    if (spec) while (tokens[end - 1].end < t.start + spec[0].length) end++;
    const [surface, span, gloss = "", lemma = t.lemma, pos = "X", infinitive = ""] = spec ?? [t.text];
    const at = span && english ? english.indexOf(span) : -1;
    const unit = {
      id: `${id}:${i}-${end}`, cue_id: id, token_start: i, token_end: end, surface, key: `${lemma}|${pos}`, lemma, pos,
      en_span: at < 0 ? null : [at, at + span.length], glossed: !!spec, shown_gloss: gloss, infinitive, p_known: spec ? 0.3 : 0.97,
    };
    words.set(unit.id, unit);
    units.push(unit);
    i = end - 1;
  }
  return { id, start_ms: 2000 + index * 4000, end_ms: 2000 + index * 4000 + 3200, es, en: english, tokens, units };
}

const cues = SCRIPT.map((c, i) => makeCue(c, i, true));
const bareCues = SCRIPT.map((c, i) => makeCue(c, i, false));
const DURATION = cues.at(-1).end_ms + 4000;

let settings, episodes, statuses, tv, llm, lexicon, jellyfin;

function reset() {
  settings = { level: "A2", help: "default", offset_ms: 0, english_mode: "always", onboarded: false };
  statuses = new Map();
  const base = { series: "La casa de al lado", season: 1, status: "ready", error: null, progress: null, watched: false, translated: true };
  episodes = [
    { ...base, id: "ep1", title: "El paquete", episode: 1 },
    { ...base, id: "ep2", title: "Sin noticias", episode: 2, translated: false },
    { ...base, id: "ep3", title: "La azotea", episode: 3, status: "new" },
    { ...base, id: "ep4", title: "Vecinos <b>ruidosos</b>", episode: 4, status: "error", error: "No Spanish subtitle found (image-based track needs OCR)." },
    { ...base, id: "film", title: "Un verano en Cádiz", series: null, season: null, episode: null, status: "new" },
  ];
  // Simulated sign-in: "starting" for half a second, then "waiting" until login_s, then done or failed.
  llm = { choice: "auto", login: null, login_s: 8, login_fail: false, logins: 0, codex: { installed: true, logged_in: false }, claude: { installed: false, logged_in: false } };
  lexicon = "ready";
  // Simulated Quick Connect: "waiting" until pair_s, then done or failed. The only API key that works is "good-key".
  jellyfin = { connected: false, source: null, url: "http://localhost:8096", user: null, media_ok: true, pairing: null, pair_s: 8, pair_fail: false, pairs: 0 };
  tv = { mode: process.env.MOCK_TV ?? "on", position: 0, paused: false, at: Date.now() };
}
reset();

const tvPosition = () => (tv.paused ? tv.position : (tv.position + Date.now() - tv.at) % DURATION);
const setTv = (position, paused) => Object.assign(tv, { position, paused, at: Date.now() });

function advanceJobs() {
  for (const [id, since] of statuses) {
    const e = episodes.find((x) => x.id === id);
    const t = (Date.now() - since) / 1000;
    e.status = t < 1 ? "queued" : t < 7 ? "analyzing" : "ready";
    e.progress = e.status === "analyzing" ? (t - 1) / 6 : null;
    e.error = e.status === "queued" ? "Trying again at 15:45." : null;
    if (e.status === "ready") statuses.delete(id);
  }
}

function llmBody() {
  let login = llm.login;
  if (login) {
    const t = (Date.now() - login.at) / 1000;
    if (!login.done && !login.error && t >= llm.login_s) {
      if (llm.login_fail) login.error = "The code was not accepted. Start again.";
      else login.done = llm.codex.logged_in = true;
    }
    const state = login.error ? "failed" : login.done ? "done" : t < 0.5 ? "starting" : "waiting";
    const waiting = state === "waiting";
    login = { state, url: waiting ? "https://auth.openai.com/codex/device" : null, code: waiting ? login.code : null, expires_in_s: waiting ? Math.max(0, Math.round(900 - t)) : null, error: login.error ?? null };
  }
  const { codex, claude } = llm;
  const usable = (name, engine) => engine.logged_in && ["auto", name].includes(llm.choice);
  return {
    choice: llm.choice,
    active: usable("codex", codex) ? "codex" : usable("claude", claude) ? "claude" : null,
    codex: { ...codex, checking: false, reason: codex.installed ? null : "The codex command was not found.", login },
    claude: { ...claude, checking: false, reason: null, command: "docker exec -it spanglisher claude auth login" },
  };
}

const USERS = ["anna", "ben"];
const connectJellyfin = (url) => Object.assign(jellyfin, { connected: true, source: "web", url: url || jellyfin.url, user: jellyfin.user ?? USERS[0] });

function jellyfinBody() {
  const p = jellyfin.pairing;
  if (p?.state === "waiting" && (Date.now() - p.at) / 1000 >= jellyfin.pair_s) {
    if (jellyfin.pair_fail) Object.assign(p, { state: "failed", code: null, error: "The code expired before it was approved." });
    else {
      Object.assign(p, { state: "done", code: null });
      connectJellyfin(p.url);
    }
  }
  const { connected, source, url, user, media_ok } = jellyfin;
  return {
    configured: source !== null, connected, checking: false, reason: null, url, user, users: connected ? USERS : [], source,
    media: connected ? { ok: media_ok, detail: media_ok ? "Media folder found." : "The media folder does not match the Jellyfin library." } : { ok: null, detail: null },
    pairing: p && { state: p.state, code: p.code, error: p.error },
  };
}

const ITEMS = [
  { item_id: 1, format: "choice", word: "paquete", sentence: "Deja el paquete en la esquina.", highlight: [8, 15], choices: ["package", "packet of crisps", "corner", "landing"], answer: 0 },
  { item_id: 2, format: "choice", word: "alquiler", sentence: "El alquiler vence mañana.", highlight: [3, 11], choices: ["neighbour", "rent", "roof", "key"], answer: 1 },
  { item_id: 3, format: "infinitive", word: "hubiera", sentence: "Si hubiera sabido la verdad…", highlight: [3, 10], choices: ["haber", "hacer", "hablar", "hervir"], answer: 0 },
  { item_id: 4, format: "self_rating", word: "azotea", sentence: "Nos vemos en la azotea.", highlight: [16, 22], choices: ["Knew it", "Vaguely", "New"], answer: 0 },
];
const quiz = (kind, items) => ({ quiz_id: `q-${kind}`, kind, items: items.map(({ answer, ...item }) => item) });

async function api(req, url, body) {
  const path = url.pathname;
  const route = `${req.method} ${path}`;
  advanceJobs();
  if (route === "GET /api/health")
    return [200, { ok: lexicon === "ready", lexicon: lexicon === "ready", lexicon_status: lexicon, lexicon_error: lexicon === "failed" ? "no connection to kaikki.org" : null, codex: { available: false, reason: "Not logged in. Run `codex login` in the container." }, jellyfin: { configured: true, connected: tv.mode !== "off", reason: tv.mode === "off" ? "Connection refused" : null } }];
  if (route === "GET /api/llm") return [200, llmBody()];
  if (route === "PUT /api/llm") {
    llm.choice = body.choice;
    return [200, llmBody()];
  }
  if (route === "POST /api/llm/codex/login") {
    const state = llmBody().codex.login?.state;
    if (state !== "starting" && state !== "waiting") llm.login = { at: Date.now(), code: `MOCK-${String(++llm.logins).padStart(4, "0")}` };
    return [202, llmBody()];
  }
  if (route === "DELETE /api/llm/codex/login") {
    llm.login = null;
    return [200, llmBody()];
  }
  if (route === "POST /api/llm/codex/logout") {
    if (statuses.size) return [409, { detail: "An episode is being analyzed. Sign out when it is done." }];
    llm.codex.logged_in = false;
    llm.login = null;
    return [200, llmBody()];
  }
  if (route === "GET /api/jellyfin") return [200, jellyfinBody()];
  if (route === "POST /api/jellyfin/pair") {
    if (jellyfinBody().pairing?.state !== "waiting")
      jellyfin.pairing = { state: "waiting", at: Date.now(), url: body.url, code: String(100000 + ++jellyfin.pairs), error: null };
    return [202, jellyfinBody()];
  }
  if (route === "DELETE /api/jellyfin/pair") {
    jellyfin.pairing = null;
    return [200, jellyfinBody()];
  }
  if (route === "PUT /api/jellyfin") {
    if (body.api_key !== undefined) {
      if (body.api_key !== "good-key") return [422, { detail: "Jellyfin did not accept this API key." }];
      connectJellyfin(body.url);
      jellyfin.pairing = null;
    }
    if (body.user !== undefined) {
      if (!USERS.includes(body.user)) return [422, { detail: "Jellyfin has no such user." }];
      jellyfin.user = body.user;
    }
    return [200, jellyfinBody()];
  }
  if (route === "DELETE /api/jellyfin") {
    Object.assign(jellyfin, { connected: false, source: null, user: null, pairing: null });
    return [200, jellyfinBody()];
  }
  if (route === "GET /api/settings") return [200, settings];
  if (route === "PUT /api/settings") return [200, Object.assign(settings, body)];
  if (route === "GET /api/episodes") return [200, episodes];
  let m = path.match(/^\/api\/episodes\/([^/]+)\/(ingest|view)$/);
  if (m) {
    const e = episodes.find((x) => x.id === m[1]);
    if (!e) return [404, { detail: "Unknown episode" }];
    if (m[2] === "ingest") {
      statuses.set(e.id, Date.now());
      Object.assign(e, { status: "queued", error: null });
      return [202, { status: "queued" }];
    }
    return [200, { episode: e, analysis: { provider: "mock", warnings: e.translated ? [] : ["Codex is not available, so there is no English and glosses are from the dictionary: not logged in"] }, forecast: { glosses: 17, lines: 12, text: "About 3 glosses every 2 lines" }, cues: e.translated ? cues : bareCues }];
  }
  if (route === "GET /api/playback") {
    const off = tv.mode === "off";
    return [200, {
      connected: !off, episode_id: off ? null : "ep1", title: off ? null : "El paquete", session_id: off ? null : "s1", device: off ? null : "Fire TV",
      can_control: tv.mode === "on", paused: tv.paused, position_ms: off ? null : Math.round(tvPosition()), server_time_ms: Date.now(), reason: off ? "Nothing playing" : null,
    }];
  }
  if (route === "POST /api/playback/command") {
    if (tv.mode !== "on") return [409, { detail: "The TV does not accept remote control." }];
    if (body.command === "seek") setTv(body.position_ms, tv.paused);
    else setTv(tvPosition(), body.command === "pause");
    return [204];
  }
  if (route === "GET /api/word") {
    const u = words.get(url.searchParams.get("unit_id"));
    if (!u) return [404, { detail: "Unknown word" }];
    return [200, {
      surface: u.surface, lemma: u.lemma, pos: u.pos, dictionary_form: u.infinitive ? u.infinitive.toLowerCase() : u.lemma,
      verb_form: u.pos === "VERB" ? "present, you (plural)" : null, gloss: u.shown_gloss || "(common word)",
      senses: [{ gloss: u.shown_gloss || "a very common word", tags: [] }, { gloss: "another, less usual sense", tags: ["Spain", "colloquial"] }],
      p_known: u.p_known, status: u.status ?? "learning",
    }];
  }
  if (route === "POST /api/taps") {
    const u = words.get(body.unit_id);
    if (!u) return [404, { detail: "Unknown word" }];
    u.status = { stop: "known", review: "review", reset: "learning" }[body.action] ?? u.status;
    return [204];
  }
  m = path.match(/^\/api\/quiz\/([^/]+)$/);
  if (req.method === "GET" && m) {
    const kind = url.searchParams.get("kind") ?? "post";
    return [200, quiz(kind, kind === "warmup" ? ITEMS.slice(0, 2) : ITEMS)];
  }
  if (route === "GET /api/placement") return [200, quiz("placement", ITEMS)];
  if (req.method === "POST" && /^\/api\/quiz\/[^/]+\/answers$/.test(path)) {
    const results = body.answers.map((a) => {
      const item = ITEMS.find((i) => i.item_id === a.item_id);
      return { item_id: a.item_id, correct: a.choice === item.answer, answer: item.answer };
    });
    const score = results.filter((r) => r.correct).length;
    return [200, {
      score, total: results.length, theta_before: 4.2, theta_after: 4.1, results,
      moved: [{ word: "paquete", direction: "up", text: "likely known now" }, { word: "alquiler", direction: "down", text: "will be glossed again" }],
    }];
  }
  if (route === "GET /api/export") return [200, { settings, words: [] }];
  return [404, { detail: "Not found" }];
}

const FILES = { "/": ["index.html", "text/html"], "/app.js": ["app.js", "text/javascript"], "/style.css": ["style.css", "text/css"] };

createServer(async (req, res) => {
  const url = new URL(req.url, "http://localhost");
  let raw = "";
  for await (const chunk of req) raw += chunk;
  const send = (status, data) => {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(data === undefined ? undefined : JSON.stringify(data));
  };
  try {
    const body = raw ? JSON.parse(raw) : {};
    if (req.method === "POST" && url.pathname === "/mock") {
      if (body.reset) reset();
      if (body.lexicon) lexicon = body.lexicon;
      if (body.jellyfin) Object.assign(jellyfin, body.jellyfin);
      if (body.tv) tv.mode = body.tv;
      if (body.codex) Object.assign(llm.codex, body.codex);
      if (body.claude) Object.assign(llm.claude, body.claude);
      if (body.login_s !== undefined) llm.login_s = body.login_s;
      if (body.login_fail !== undefined) llm.login_fail = body.login_fail;
      if (body.position_ms !== undefined || body.paused !== undefined) setTv(body.position_ms ?? tvPosition(), body.paused ?? tv.paused);
      return send(204);
    }
    if (url.pathname.startsWith("/api/")) return send(...(await api(req, url, body)));
    const file = FILES[url.pathname];
    if (!file) return send(404, { detail: "Not found" });
    res.writeHead(200, { "Content-Type": `${file[1]}; charset=utf-8` });
    res.end(await readFile(DIST + file[0]));
  } catch (error) {
    send(500, { detail: String(error) });
  }
}).listen(PORT, () => console.log(`mock on http://localhost:${PORT}`));
