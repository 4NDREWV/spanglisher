import { h } from "./dom.ts";
import { HUES, linkLine, type Segment } from "./logic.ts";
import type { Cue, Unit } from "./types.ts";

export interface LineOptions {
  showEnglish: boolean;
  /** Shown in place of the English line (tap to reveal). */
  reveal?: () => void;
  onWord: (unit: Unit) => void;
}

const linkClass = (link: number) => `link hue-${link % HUES} style-${link % 3}`;
const badge = (link: number) => h("sup", { class: "badge", "aria-hidden": "true" }, link + 1);

function spanish(segment: Segment, options: LineOptions): Node {
  const unit = segment.unit!;
  // Without a visible English counterpart the gloss goes under the word.
  const linked = segment.link !== null && options.showEnglish;
  const hint = unit.glossed ? [linked ? "" : unit.shown_gloss, unit.infinitive].filter(Boolean).join("; ") : "";
  const classes = ["word", segment.link !== null ? linkClass(segment.link) : unit.glossed ? "unlinked" : ""];
  return h(
    "button",
    { type: "button", class: classes.join(" ").trim(), "data-unit": unit.id, onclick: () => options.onWord(unit) },
    h("span", {}, h("span", { class: "surface" }, segment.text), segment.link !== null ? badge(segment.link) : null),
    hint ? h("span", { class: "hint", lang: "en" }, hint) : null,
  );
}

/** Keeps punctuation on the same row as the word it touches. */
function spanishLine(segments: Segment[], options: LineOptions): Node[] {
  const out: Node[] = [];
  let glue: HTMLElement | null = null; // the group around the last word
  segments.forEach((segment, i) => {
    if (segment.unit) {
      const lead = segments[i - 1]?.unit ? "" : (segments[i - 1]?.text.match(/[^\s]*$/)?.[0] ?? "");
      glue = h("span", { class: "glue" }, lead, spanish(segment, options));
      out.push(glue);
      return;
    }
    let text = segment.text;
    const trail = glue ? text.match(/^[^\s]*/)![0] : "";
    glue?.append(trail);
    text = text.slice(trail.length);
    if (segments[i + 1]?.unit) text = text.replace(/[^\s]*$/, "");
    out.push(document.createTextNode(text));
  });
  return out;
}

export function renderLine(cue: Cue, options: LineOptions): HTMLElement {
  const line = linkLine(cue);
  const es = h("p", { class: "es", lang: "es" }, spanishLine(line.es, options));
  let en: HTMLElement | null = null;
  if (cue.en && options.showEnglish) {
    en = h(
      "p",
      { class: "en" },
      line.en.map((s) =>
        s.link === null ? s.text : h("span", { class: linkClass(s.link) }, s.text, badge(s.link)),
      ),
    );
  } else if (cue.en && options.reveal) {
    en = h("p", { class: "en" }, h("button", { type: "button", class: "reveal", onclick: options.reveal }, "Show English"));
  }
  return h("div", { class: "line" }, es, en);
}
