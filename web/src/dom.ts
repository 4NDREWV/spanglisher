type Child = Node | string | number | false | null | undefined;
type Props = Record<string, unknown>;

/** Element builder. Strings always become text nodes, never HTML. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Props = {},
  ...children: (Child | Child[])[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) el.addEventListener(name.slice(2), value as EventListener);
    else if (name === "class") el.className = String(value);
    else el.setAttribute(name, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === false || child === null || child === undefined) continue;
    el.append(child instanceof Node ? child : String(child));
  }
  return el;
}

let toastTimer = 0;

export function toast(message: string): void {
  const box = document.getElementById("toast")!;
  box.textContent = message;
  // Re-open so the toast sits above an open dialog in the top layer.
  if (box.matches(":popover-open")) box.hidePopover();
  box.showPopover();
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => box.hidePopover(), 4000);
}

/** A radio group drawn as a row (or column) of large cards. */
export function choiceGroup<T extends string>(
  legend: string,
  name: string,
  options: { value: T; label: string; hint?: string }[],
  selected: T,
  onChange: (value: T) => void,
  layout: "row" | "column" = "row",
): HTMLFieldSetElement {
  return h(
    "fieldset",
    { class: `choices ${layout}` },
    h("legend", {}, legend),
    options.map((o) =>
      h(
        "label",
        { class: "choice" },
        h("input", { type: "radio", name, value: o.value, checked: o.value === selected, onchange: () => onChange(o.value) }),
        h("span", {}, h("strong", {}, o.label), o.hint ? h("small", {}, o.hint) : null),
      ),
    ),
  );
}
