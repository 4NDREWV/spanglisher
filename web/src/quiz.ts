import { api, errorText } from "./api.ts";
import { h } from "./dom.ts";
import type { Quiz, QuizItem, QuizResult } from "./types.ts";

function sentence(item: QuizItem): HTMLElement {
  const text = item.sentence.replace(/\n/g, " ");
  const span = item.highlight;
  return h(
    "p",
    { class: "sentence", lang: "es" },
    span ? [text.slice(0, span[0]), h("mark", {}, text.slice(span[0], span[1])), text.slice(span[1])] : text,
  );
}

const PROMPTS: Record<QuizItem["format"], string> = {
  choice: "What does it mean here?",
  self_rating: "Did you know this word?",
  infinitive: "Which infinitive is this?",
};

export function quizScreen(root: HTMLElement, episodeId: string | null, kind: "post" | "warmup" | "placement"): () => void {
  let alive = true;
  const answers: { item_id: number | string; choice: number | null }[] = [];
  const exit = episodeId && kind === "warmup" ? `#/watch/${encodeURIComponent(episodeId)}` : "#/";
  const title = kind === "placement" ? "Level check" : kind === "warmup" ? "Warm-up" : "Quiz";
  const body = h("div", { class: "quiz" }, h("p", { class: "muted" }, "Loading…"));
  root.replaceChildren(
    h("header", { class: "bar" }, h("h1", {}, title), h("a", { class: "button quiet", href: exit }, "Close")),
    body,
  );

  const failed = (error: unknown, retry: () => void) =>
    body.replaceChildren(h("p", { class: "error" }, errorText(error)), h("button", { type: "button", onclick: retry }, "Try again"));

  const ask = (quiz: Quiz) => {
    const item = quiz.items[answers.length];
    if (!item) return void submit(quiz);
    const answer = (choice: number | null) => {
      answers.push({ item_id: item.item_id, choice });
      ask(quiz);
    };
    const first = h("h2", { tabindex: -1 }, item.format === "choice" && !item.sentence ? "What does it mean?" : PROMPTS[item.format]);
    body.replaceChildren(
      h("p", { class: "count" }, `${answers.length + 1} of ${quiz.items.length}`),
      h("progress", { max: quiz.items.length, value: answers.length, "aria-label": "Quiz progress" }),
      item.sentence ? sentence(item) : h("p", { class: "sentence", lang: "es" }, h("mark", {}, item.word)),
      first,
      h(
        "div",
        { class: "options" },
        item.choices.map((c, i) => h("button", { type: "button", onclick: () => answer(i) }, c)),
        item.format === "self_rating" ? null : h("button", { type: "button", class: "quiet", onclick: () => answer(null) }, "Don't know"),
      ),
    );
    first.focus({ preventScroll: true });
  };

  const submit = async (quiz: Quiz) => {
    body.replaceChildren(h("p", { class: "muted" }, "Checking…"));
    try {
      const result = await api.answers(quiz.quiz_id, answers);
      if (alive) summary(quiz, result);
    } catch (error) {
      if (alive) failed(error, () => void submit(quiz));
    }
  };

  const summary = (quiz: Quiz, result: QuizResult) => {
    const byId = new Map(quiz.items.map((i) => [i.item_id, i]));
    const chosen = new Map(answers.map((a) => [a.item_id, a.choice]));
    const wrong = result.results.filter((r) => !r.correct && byId.has(r.item_id));
    const change = result.theta_after - result.theta_before;
    const heading = h("h2", { class: "score", tabindex: -1 }, `You got ${result.score} of ${result.total}`);
    body.replaceChildren(
      heading,
      // A lower theta means a larger vocabulary.
      h("p", { class: "muted" }, change < -0.01 ? "Your estimated vocabulary went up." : change > 0.01 ? "Your estimated vocabulary went down a little." : "Your estimated level stayed about the same."),
      // Self-ratings are recorded but not scored.
      result.total < result.results.length ? h("p", { class: "muted" }, "Self-ratings are saved but not scored.") : "",
      result.moved.length
        ? h(
            "section",
            {},
            h("h3", {}, "What moved"),
            h(
              "ul",
              { class: "moved" },
              result.moved.map((m) =>
                h("li", { class: m.direction }, h("span", { "aria-label": m.direction }, m.direction === "up" ? "▲" : "▼"), // The server's text may already begin with the word.
                m.text.startsWith(`${m.word}:`) ? h("span", {}, m.text) : [h("strong", { lang: "es" }, m.word), h("span", {}, m.text)]),
              ),
            ),
          )
        : "",
      wrong.length
        ? h(
            "section",
            {},
            h("h3", {}, "To review"),
            wrong.map((r) => {
              const item = byId.get(r.item_id)!;
              const mine = chosen.get(r.item_id);
              const picked = mine === null || mine === undefined ? "Don't know" : item.choices[mine];
              return h(
                "article",
                { class: "review" },
                h("strong", { lang: "es" }, item.word),
                item.sentence ? sentence(item) : null,
                item.format === "self_rating"
                  ? h("p", { class: "muted" }, `You said: ${picked}`)
                  : [h("p", { class: "right" }, `Answer: ${item.choices[r.answer] ?? "not available"}`), h("p", { class: "muted" }, `You chose: ${picked}`)],
              );
            }),
          )
        : "",
      h("a", { class: "button primary wide", href: exit }, kind === "warmup" ? "Start watching" : "Back to episodes"),
    );
    window.scrollTo(0, 0);
    heading.focus({ preventScroll: true });
  };

  const load = async () => {
    try {
      const quiz = kind === "placement" ? await api.placement() : await api.quiz(episodeId!, kind);
      if (!alive) return;
      if (!quiz.items.length) {
        body.replaceChildren(h("p", {}, "Nothing to quiz yet."), h("a", { class: "button primary", href: exit }, "Back"));
      } else ask(quiz);
    } catch (error) {
      if (alive) failed(error, () => void load());
    }
  };
  void load();
  return () => {
    alive = false;
  };
}
