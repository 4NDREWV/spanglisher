import { api, errorText } from "./api.ts";
import { h, toast } from "./dom.ts";
import { plainPos } from "./logic.ts";
import type { TapAction, Unit, Word } from "./types.ts";

const dialog = () => document.getElementById("sheet") as HTMLDialogElement;
let request = 0;

export function closeSheet(): void {
  if (dialog().open) dialog().close();
}

/** Bottom sheet with the dictionary entry. `onSaved` runs after a tap was stored. */
export async function openWord(episodeId: string, unit: Unit, onSaved: () => void): Promise<void> {
  const box = dialog();
  const mine = ++request;
  const close = h("button", { class: "close", type: "button", "aria-label": "Close", onclick: closeSheet }, "✕");
  const body = h("div", { class: "sheet-body" }, h("p", { class: "muted" }, "Looking up…"));
  box.replaceChildren(h("div", { class: "sheet-head" }, h("h2", { id: "sheet-title", lang: "es" }, unit.surface), close), body);
  // A click whose target is the dialog itself landed on the backdrop.
  box.onclick = (event) => {
    if (event.target === box) closeSheet();
  };
  if (!box.open) box.showModal();
  close.focus();

  let word: Word;
  try {
    word = await api.word(episodeId, unit.id);
  } catch (error) {
    if (mine === request) body.replaceChildren(h("p", { class: "error" }, errorText(error)));
    return;
  }
  if (mine !== request) return;
  renderWord(body, word, episodeId, unit, onSaved);
}

function renderWord(body: HTMLElement, word: Word, episodeId: string, unit: Unit, onSaved: () => void): void {
  let status = word.status;
  let chosen: TapAction | null = null;
  const actions = h("div", { class: "actions" });
  const note = h("p", { class: "muted note", role: "status" });

  const draw = () => {
    const list: [TapAction, string][] = [
      ["knew", "Knew it"],
      ["didnt_know", "Didn't know"],
      ["review", "Review"],
      status === "known" ? ["reset", "Gloss again"] : ["stop", "Stop glossing"],
    ];
    actions.replaceChildren(
      ...list.map(([action, label]) =>
        h("button", { type: "button", "aria-pressed": String(chosen === action), onclick: () => void send(action) }, label),
      ),
    );
  };

  const messages: Record<TapAction, string> = {
    knew: "Saved: you knew it.",
    didnt_know: "Saved: you didn't know it.",
    review: "Added to review.",
    stop: "This word won't be glossed again.",
    reset: "This word can be glossed again.",
  };

  const send = async (action: TapAction) => {
    const before = { status, chosen };
    status = action === "stop" ? "known" : action === "review" ? "review" : action === "reset" ? "learning" : status;
    chosen = action === "stop" || action === "reset" ? null : action;
    note.textContent = messages[action];
    draw();
    actions.querySelector<HTMLButtonElement>(action === "stop" || action === "reset" ? "button:last-child" : "[aria-pressed=true]")?.focus();
    try {
      await api.tap(episodeId, unit.id, action);
      onSaved();
    } catch (error) {
      ({ status, chosen } = before);
      note.textContent = "Not saved.";
      draw();
      toast(`Not saved. ${errorText(error)}`);
    }
  };

  const facts: [string, string | null][] = [
    ["Dictionary form", word.dictionary_form],
    ["Type", plainPos(word.pos)],
    ["Form here", word.verb_form],
  ];
  draw();
  body.replaceChildren(
    h("p", { class: "gloss" }, word.gloss || "No short gloss"),
    h(
      "dl",
      {},
      facts.filter(([, v]) => v).flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]),
    ),
    word.senses.length
      ? h(
          "ol",
          { class: "senses" },
          word.senses.map((s) => h("li", {}, s.gloss, s.tags.length ? h("small", {}, ` ${s.tags.join(", ")}`) : null)),
        )
      : h("p", { class: "muted" }, "No dictionary entry."),
    actions,
    note,
  );
}
