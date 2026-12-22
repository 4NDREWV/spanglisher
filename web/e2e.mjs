// Browser walk through every screen. Against web/mock.mjs (detected by POST /mock) it also drives the
// simulated TV and checks edge cases; against the real server it takes a generic path and saves what the
// server says, without assuming titles or words.
// BASE_URL=http://localhost:8765 node e2e.mjs ; SHOTS and CHROMIUM override the paths.
import assert from "node:assert/strict";
import { existsSync, mkdirSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "playwright-core";

const BASE = process.env.BASE_URL ?? "http://localhost:8765";
const SHOTS = process.env.SHOTS ?? join(tmpdir(), "spanglisher-shots");
mkdirSync(SHOTS, { recursive: true });

function findChromium() {
  if (process.env.CHROMIUM) return process.env.CHROMIUM;
  const root = process.env.PLAYWRIGHT_BROWSERS_PATH ?? "/ms-playwright";
  for (const dir of existsSync(root) ? readdirSync(root) : []) {
    const path = `${root}/${dir}/chrome-linux64/chrome`;
    if (dir.startsWith("chromium-") && existsSync(path)) return path;
  }
  return undefined;
}

const postMock = (body) => fetch(`${BASE}/mock`, { method: "POST", body: JSON.stringify(body) });
const isMock = (await postMock({})).status === 204;
const mock = async (body) => {
  if (isMock) assert.equal((await postMock(body)).status, 204);
};

const browser = await chromium.launch({ executablePath: findChromium() });
const context = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, deviceScaleFactor: 1 });
const page = await context.newPage();
page.setDefaultTimeout(8000);
const errors = [];
let expected = null; // a console error that the current step provokes on purpose
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => {
  if ((m.type() === "error" || m.type() === "warning") && !expected?.test(m.text())) errors.push(m.text());
});

let n = 0;
const shot = (name) => page.screenshot({ path: `${SHOTS}/${String(++n).padStart(2, "0")}-${name}.png` });
const button = (name) => page.getByRole("button", { name, exact: true });
const noOverflow = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "horizontal overflow");
const smallTargets = () =>
  page.$$eval("button:not(.word), a.button, .choice, select, input[type=url], input[type=password], summary", (els) =>
    els.filter((e) => e.offsetParent && (e.getBoundingClientRect().height < 44 || e.getBoundingClientRect().width < 44)).map((e) => e.textContent));

const without = () => page.getByText("Without Jellyfin the app cannot follow the TV.");
const connected = () => page.getByText("Connected", { exact: true });

// Onboarding Jellyfin step: Quick Connect cancel, failure, reload and success, then the API key way.
async function jellyfinWalk() {
  // Already connected: the step is left out.
  await mock({ jellyfin: { connected: true, source: "env" } });
  await button("Start").click();
  await button("Sign in with ChatGPT").waitFor();
  await mock({ reset: true, tv: "on", position_ms: 14500 });
  await page.goto(BASE);
  await button("Start").click();

  const quick = button("Connect with Quick Connect");
  await quick.waitFor();
  await without().waitFor();
  const address = page.getByLabel("Jellyfin address");
  assert.equal(await address.inputValue(), "http://localhost:8096");
  assert.equal(await page.getByLabel("API key").isVisible(), false);
  await noOverflow();
  assert.deepEqual(await smallTargets(), []);
  await shot("jellyfin");
  await button("Skip for now").click();
  await button("Sign in with ChatGPT").waitFor();
  await page.goBack();
  await quick.waitFor();

  await mock({ jellyfin: { pair_s: 600 } });
  await quick.click();
  const code = page.locator(".code");
  await code.waitFor();
  await page.getByText("open your profile > Quick Connect").waitFor();
  await page.evaluate(() => Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true }));
  await button("Copy code").click();
  await page.getByText("Copied", { exact: true }).waitFor();
  assert.equal(await page.evaluate(() => String(getSelection())), await code.textContent());
  await page.waitForTimeout(2500);
  assert.equal(await page.evaluate(() => document.activeElement?.textContent), "Copy code", "polling moved focus");
  await noOverflow();
  assert.deepEqual(await smallTargets(), []);
  await shot("jellyfin-code");
  await button("Cancel").click();
  await quick.waitFor();

  await mock({ jellyfin: { pair_fail: true, pair_s: 1 } });
  await quick.click();
  await page.getByText("The code expired before it was approved.").first().waitFor();
  await shot("jellyfin-failed");

  await mock({ jellyfin: { pair_fail: false, pair_s: 600 } });
  await button("Try again").click();
  await code.waitFor();
  const first = await code.textContent();
  await page.reload();
  await code.waitFor();
  assert.equal(await code.textContent(), first, "reload changed the code");
  await mock({ jellyfin: { pair_s: 0 } });
  await connected().waitFor();
  await button("Continue").waitFor();
  assert.equal(await without().isVisible(), false);

  const user = page.getByLabel("Follow the playback of");
  assert.equal(await user.inputValue(), "anna");
  await user.selectOption("ben");
  await page.waitForTimeout(500);
  await page.reload();
  await connected().waitFor();
  assert.equal(await user.inputValue(), "ben", "user not saved");
  await noOverflow();
  assert.deepEqual(await smallTargets(), []);
  await shot("jellyfin-connected");

  await button("Disconnect").click();
  await button("Keep connected").click();
  await button("Disconnect").click();
  await button("Yes, disconnect").click();
  await quick.waitFor();

  await page.getByText("Use an API key instead").click();
  const key = page.getByLabel("API key");
  assert.equal(await key.getAttribute("type"), "password");
  assert.equal(await key.getAttribute("autocomplete"), "off");
  assert.equal(await key.inputValue(), "");
  await key.fill("wrong");
  expected = /status of 422/;
  await button("Save").click();
  await page.getByText("Jellyfin did not accept this API key.").waitFor();
  assert.equal(await key.inputValue(), "wrong");
  await noOverflow();
  assert.deepEqual(await smallTargets(), []);
  await shot("jellyfin-key-wrong");
  await key.fill("good-key");
  await key.press("Enter");
  await connected().waitFor();
  expected = null;
  await button("Continue").click();
}

// The Jellyfin section of Settings: media warning, a connection from .env, and no old row.
async function jellyfinSettingsWalk() {
  await mock({ jellyfin: { media_ok: false } });
  await page.goto(`${BASE}/#/settings`);
  await page.getByText("The media folder does not match the Jellyfin library.").waitFor();
  assert.equal(await page.locator(".health", { hasText: "Jellyfin" }).count(), 0);
  await button("Disconnect").waitFor();
  const section = page.locator("section", { has: page.getByRole("heading", { name: "Jellyfin", exact: true }) });
  await section.screenshot({ path: `${SHOTS}/${String(++n).padStart(2, "0")}-settings-jellyfin.png` });
  await mock({ jellyfin: { source: "env", media_ok: true } });
  await page.reload();
  await page.getByText("This connection comes from .env on the server.").waitFor();
  assert.equal(await button("Disconnect").count(), 0);
  await noOverflow();
}

// Onboarding sign-in: cancel, failure and retry, reload while waiting, then done.
async function signInWalk() {
  await button("Sign in with ChatGPT").waitFor();
  await button("Skip for now").waitFor();
  assert.equal(await page.getByText("Claude").filter({ visible: true }).count(), 0, "Claude is not offered during onboarding");
  await noOverflow();
  await shot("connect");

  await mock({ login_s: 600 });
  await button("Sign in with ChatGPT").click();
  const code = page.locator(".code");
  await code.waitFor();
  const link = page.getByRole("link", { name: "Open ChatGPT sign-in" });
  assert.equal(await link.getAttribute("href"), "https://auth.openai.com/codex/device");
  assert.equal(await link.getAttribute("rel"), "noopener noreferrer");
  await page.getByText(/expires in 1[45]:\d\d/).waitFor();
  // Plain http has no clipboard: the selection fallback must still copy.
  await page.evaluate(() => Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true }));
  await button("Copy code").focus();
  await button("Copy code").click();
  await page.getByText("Copied", { exact: true }).waitFor();
  assert.equal(await page.evaluate(() => String(getSelection())), await code.textContent());
  await page.waitForTimeout(2500);
  assert.equal(await page.evaluate(() => document.activeElement?.textContent), "Copy code", "polling moved focus");
  assert.deepEqual(await smallTargets(), []);
  await noOverflow();
  await shot("connect-code");

  await button("Cancel").click();
  await button("Sign in with ChatGPT").waitFor();

  await mock({ login_fail: true, login_s: 1.5 });
  await button("Sign in with ChatGPT").click();
  await page.getByText("The code was not accepted").first().waitFor();
  await shot("connect-failed");

  await mock({ login_fail: false, login_s: 600 });
  await button("Try again").click();
  await code.waitFor();
  const first = await code.textContent();
  await page.reload();
  await code.waitFor();
  assert.equal(await code.textContent(), first, "reload changed the code");
  await mock({ login_s: 0 });
  await page.getByText("Signed in", { exact: true }).waitFor();
  await button("Continue").waitFor();
  await shot("connect-done");
  await button("Continue").click();
}

// Settings: Claude states, the saved engine choice, sign-out, and the line on the episode list.
async function engineWalk() {
  const nextShot = (name) => `${SHOTS}/${String(++n).padStart(2, "0")}-${name}.png`;
  await page.goto(`${BASE}/#/settings`);
  await page.getByText("Not installed on this server; see README.").waitFor();
  assert.equal(await page.getByRole("radio", { name: "Claude", exact: true }).count(), 0);
  await mock({ claude: { installed: true } });
  await page.reload();
  await page.getByText("docker exec -it spanglisher claude auth login").waitFor();
  assert.equal(await page.getByRole("button", { name: /claude.*sign|sign.*claude/i }).count(), 0);
  assert.equal(await page.locator(".translation input:not([type=radio])").count(), 0);
  await noOverflow();
  assert.deepEqual(await smallTargets(), []);
  await page.locator(".translation").screenshot({ path: nextShot("translation-claude") });
  await mock({ claude: { logged_in: true } });
  await page.locator(".engine", { hasText: "Claude" }).getByText("Signed in").waitFor({ timeout: 8000 });

  await page.getByText("Dictionary only").click();
  await page.waitForTimeout(500);
  await page.reload();
  await page.getByRole("radio", { name: "Dictionary only" }).waitFor();
  assert.ok(await page.getByRole("radio", { name: "Dictionary only" }).isChecked(), "choice not saved");
  await page.getByText("Automatic").click();

  await mock({ claude: { installed: false, logged_in: false } });
  await button("Sign out").click();
  await button("Keep signed in").click();
  await button("Sign out").click();
  await button("Yes, sign out").click();
  await button("Sign in with ChatGPT").waitFor();

  await page.goto(`${BASE}/#/`);
  await page.getByRole("link", { name: "No translation engine is signed in" }).waitFor();
  await noOverflow();
  await shot("episodes-no-engine");

  await postMock({ lexicon: "building" });
  await page.reload();
  await page.getByText("The dictionary is being built.").waitFor();
  await shot("episodes-dictionary-building");
  await postMock({ lexicon: "ready" });
  await page.getByText("The dictionary is being built.").waitFor({ state: "detached", timeout: 8000 }).catch(async () => {
    assert.equal(await page.getByText("The dictionary is being built.").count(), 0);
  });
}

async function mockWalk() {
  await mock({ reset: true, tv: "on", position_ms: 14500 });
  await page.goto(BASE);
  await page.getByText("Your Spanish level").waitFor();
  await noOverflow();
  await shot("setup");
  await jellyfinWalk();
  await signInWalk();

  await page.getByText("Now playing:").waitFor();
  assert.equal(await page.getByText("Vecinos <b>ruidosos</b>").count(), 0 + 1, "server text is shown as text");
  await page.getByText("no translation").waitFor();
  await noOverflow();
  assert.deepEqual(await smallTargets(), []);
  await shot("episodes");
  await button("Analyze").first().click();
  await page.getByRole("progressbar").first().waitFor();
  await page.getByText(/Analyzing \d+%/).waitFor();
  assert.equal(await button("Analyze again").count(), 1);
  await shot("analyzing");

  await mock({ position_ms: 14500 });
  await page.getByText("Now playing:").click();
  await page.getByText("Synced with TV").waitFor();
  await page.getByText("Quick warm-up: 2 words").waitFor();
  await shot("viewer-warmup");
  await button("Skip").click();
  const current = page.locator(".current .es");
  await mock({ position_ms: 6200, paused: false });
  await page.locator(".current .es", { hasText: "cuenta" }).waitFor();
  await page.locator(".current .es", { hasText: "nubes" }).waitFor();
  await shot("viewer-dotted");
  await mock({ position_ms: 18500, paused: true });
  await page.locator(".current .es", { hasText: "hubiera" }).waitFor();
  assert.deepEqual(await smallTargets(), []);
  await noOverflow();
  await shot("viewer-links");
  assert.ok((await page.locator(".current .en .link").count()) >= 1);
  assert.ok((await page.locator(".current .unlinked").count()) >= 1);
  const controlsTop = () => page.locator(".controls").evaluate((e) => e.getBoundingClientRect().top);
  const top = await controlsTop();

  await button("Play").click();
  await button("Pause").click();
  await page.waitForTimeout(1800);
  await button("Forward 10 seconds").click();
  await page.locator(".current .es", { hasText: "embarazada" }).or(page.locator(".current .es", { hasText: "veranos" })).waitFor();
  assert.equal(await controlsTop(), top, "controls moved between lines");

  await current.locator(".word").last().click();
  await page.getByText("Dictionary form").waitFor();
  await shot("word-sheet");
  await button("Stop glossing").click();
  await button("Gloss again").waitFor();
  await button("Review").click();
  await shot("word-sheet-saved");
  await page.keyboard.press("Escape");
  await page.locator("#sheet[open]").waitFor({ state: "detached" });
  await current.locator(".word").first().click();
  await page.mouse.click(195, 30); // backdrop
  await page.locator("#sheet[open]").waitFor({ state: "detached" });

  await button("Keep screen on").click();
  await button("Screen stays on").click();

  await button("Lines").click();
  await page.locator(".transcript li[aria-current]").waitFor();
  await shot("lines");
  await page.mouse.move(195, 400);
  await page.mouse.wheel(0, -2000);
  await button("Back to now").waitFor();
  await shot("lines-scrolled");
  await page.getByRole("button", { name: "Jump to 0:02" }).click();
  await page.locator(".transcript li[aria-current]", { hasText: "paquete" }).waitFor();
  await button("Live").click();

  // A network blip: the clock keeps running and says it is reconnecting.
  await button("Play").click();
  expected = /ERR_FAILED|Failed to load resource/;
  await page.route("**/api/playback", (r) => r.abort());
  await page.getByText("Reconnecting").waitFor();
  const before = await page.locator(".time").textContent();
  await page.waitForTimeout(1500);
  assert.notEqual(await page.locator(".time").textContent(), before);
  await shot("reconnecting");
  await page.unroute("**/api/playback");
  await page.getByText("Synced with TV").waitFor();
  expected = null;

  // TV without remote control, then no TV at all (manual clock).
  await mock({ tv: "nocontrol" });
  await page.getByText("Use the TV remote").waitFor();
  assert.equal(await button("Pause").isVisible(), false);
  await mock({ tv: "off" });
  await page.reload();
  await button("Start").waitFor();
  await page.getByText("Press Start").waitFor();
  await shot("manual-start");
  await button("Start").click();
  await page.locator(".current .es").waitFor();
  await button("Subtitles half a second later in the show").click();
  await page.getByText("Sync +0.5 s").waitFor();
  await button("Lines").click();
  await page.locator(".transcript li").last().locator(".jump").click();
  await button("Live").click();
  await page.locator(".current .es", { hasText: "azotea" }).waitFor();
  await page.locator(".finish.primary").waitFor({ timeout: 10000 });
  await shot("manual-end");

  await page.setViewportSize({ width: 844, height: 390 });
  await noOverflow();
  await shot("landscape");
  await page.setViewportSize({ width: 1280, height: 800 });
  await shot("desktop");
  await page.setViewportSize({ width: 390, height: 844 });

  await page.getByRole("link", { name: "Finish and quiz" }).click();
  await page.getByText("1 of 4").waitFor();
  await shot("quiz");
  await button("package").click();
  await button("Don't know").click();
  await button("haber").click();
  await button("New").click();
  await page.getByText("You got 2 of 4").waitFor();
  await page.getByText("To review").waitFor();
  await noOverflow();
  await shot("quiz-summary");

  await page.goto(`${BASE}/#/settings`);
  await page.getByRole("radio", { name: "Automatic" }).waitFor();
  await page.getByText("Tap to reveal").click();
  await noOverflow();
  assert.deepEqual(await smallTargets(), []);
  await shot("settings");
  await page.screenshot({ path: `${SHOTS}/${String(++n).padStart(2, "0")}-settings-full.png`, fullPage: true });

  await page.goto(`${BASE}/#/watch/ep1`);
  await button("Start").click();
  await button("Show English").first().waitFor();
  await shot("tap-to-reveal");
  await page.locator(".current").getByRole("button", { name: "Show English" }).click();
  await page.locator(".current .en .link, .current .en:not(:has(button))").first().waitFor();

  await page.goto(`${BASE}/#/watch/ep2`);
  await page.getByText("so there is no English").waitFor();
  await shot("warning");
  await button("Dismiss").click();
  await button("Start").click();
  await page.locator(".current .hint").first().waitFor();
  await shot("no-translation");

  await engineWalk();
  await jellyfinSettingsWalk();

  await page.goto(`${BASE}/#/placement`);
  await page.getByText("1 of 4").waitFor();
}

async function realWalk() {
  const api = async (path) => (await fetch(BASE + path)).json();
  await page.goto(BASE);
  if (!(await api("/api/settings")).onboarded) {
    await page.getByText("Your Spanish level").waitFor();
    await shot("setup");
    await button("Start").click();
    // Jellyfin and then translation, each only when not set up yet.
    for (let step = 0; step < 2; step++) {
      await page.locator(".episode").first().or(button("Skip for now")).waitFor();
      if (!(await button("Skip for now").count())) break;
      const at = page.url();
      await button("Skip for now").click();
      await page.waitForURL((url) => url.href !== at);
    }
  }
  await page.locator(".episode").first().waitFor();
  await shot("episodes");
  if (await button("Analyze").count()) {
    await button("Analyze").first().click();
    await page.getByRole("progressbar").first().waitFor();
    await shot("analyzing");
  }
  await page.locator(".episode.ready").first().waitFor({ timeout: 40000 });
  await noOverflow();
  await shot("episodes-ready");
  await page.locator(".episode.ready").first().click();
  await page.locator(".transcript li").first().waitFor({ state: "attached" });

  const tv = (await api("/api/playback")).connected;
  if (tv) await page.getByText("Synced with TV").waitFor();
  else await button("Start").click();
  await shot("viewer-open");
  if (await button("Dismiss").count()) await button("Dismiss").click();
  if (await button("Skip").count()) await button("Skip").click();

  // Jump to the line with the most colour links, which also seeks the TV, then pause.
  await button("Lines").click();
  const best = await page.$$eval(".transcript li", (items) => {
    const count = items.map((li) => li.querySelectorAll(".link, .unlinked").length);
    return count.indexOf(Math.max(...count));
  });
  await page.locator(".transcript li .jump").nth(best).click();
  await page.locator(".transcript li[aria-current]").waitFor();
  await shot("lines");
  await button("Live").click();
  if (await button("Pause").isVisible()) await button("Pause").click();
  await page.waitForTimeout(2500);
  await page.locator(".current .es").waitFor();
  assert.deepEqual(await smallTargets(), []);
  await noOverflow();
  await shot("viewer-line");
  if (tv && (await button("Play").isVisible())) {
    assert.equal((await api("/api/playback")).paused, true, "pause did not reach the TV");
    const before = (await api("/api/playback")).position_ms;
    await button("Forward 10 seconds").click();
    await page.waitForTimeout(2000);
    const after = (await api("/api/playback")).position_ms;
    assert.ok(Math.abs(after - before - 10000) < 1500, `seek moved the TV by ${after - before} ms`);
    await button("Back 10 seconds").click();
    await page.waitForTimeout(2000);
  }

  const glossed = page.locator(".current .word.link, .current .word.unlinked");
  await ((await glossed.count()) ? glossed : page.locator(".current .word")).first().click();
  await page.getByText("Dictionary form").waitFor();
  await shot("word-sheet");
  await button("Didn't know").click();
  await page.getByText("Saved: you didn't know it.").waitFor();
  await page.waitForTimeout(800);
  assert.equal(await page.getByText("Not saved.").count(), 0);
  await shot("word-sheet-saved");
  await page.keyboard.press("Escape");

  await page.getByRole("link", { name: "Finish and quiz" }).click();
  await page.locator(".options button").first().waitFor();
  await shot("quiz");
  const total = Number((await page.locator(".count").textContent()).split(" of ")[1]);
  for (let i = 1; i <= total; i++) {
    await page.getByText(`${i} of ${total}`, { exact: true }).waitFor();
    await page.locator(".options button").first().click();
  }
  await page.getByText(/You got \d+ of \d+/).waitFor();
  await noOverflow();
  await shot("quiz-summary");

  await page.goto(`${BASE}/#/settings`);
  await page.locator(".health").first().waitFor();
  await page.waitForTimeout(2000);
  await noOverflow();
  await shot("settings");
  await page.screenshot({ path: `${SHOTS}/${String(++n).padStart(2, "0")}-settings-full.png`, fullPage: true });

  await page.goto(`${BASE}/#/placement`);
  await page.locator(".options button").first().waitFor();
  await shot("placement");
}

try {
  await (isMock ? mockWalk() : realWalk());
  assert.deepEqual(errors, []);
  console.log(`e2e passed, ${n} screenshots in ${SHOTS}`);
} catch (error) {
  await page.screenshot({ path: `${SHOTS}/failure.png` });
  console.error(errors);
  throw error;
} finally {
  await browser.close();
}
