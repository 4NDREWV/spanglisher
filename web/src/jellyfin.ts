// The "Jellyfin" panel: connecting the server to Jellyfin, used by onboarding and Settings.
import { api } from "./api.ts";
import { h } from "./dom.ts";
import { jellyfinPollMs, jellyfinView } from "./logic.ts";
import { copyButton, livePanel, muted, slot } from "./panel.ts";
import type { Jellyfin } from "./types.ts";

export function jellyfinPanel({ onStatus }: { onStatus?: (jellyfin: Jellyfin) => void } = {}): { element: HTMLElement; stop: () => void } {
  let confirming = false;
  let edited = false;
  const part = slot(null);

  // The fields are made once, so what was typed survives a redraw.
  const address = h("input", { type: "url", id: "jellyfin-url", autocomplete: "off", spellcheck: "false", oninput: () => (edited = true) });
  const apiKey = h("input", { type: "password", id: "jellyfin-key", autocomplete: "off" });
  const keyError = h("p", { class: "error", role: "alert" });
  const typedUrl = () => address.value.trim();
  const saveKey = (event: Event) => {
    event.preventDefault();
    const key = apiKey.value.trim();
    keyError.textContent = key ? "" : "Enter the API key.";
    if (!key) return;
    void panel.act(
      async () => {
        const next = await api.saveJellyfin({ url: typedUrl(), api_key: key });
        apiKey.value = "";
        return next;
      },
      (message) => (keyError.textContent = message),
    );
  };
  const useKey = h(
    "details",
    {},
    h("summary", {}, "Use an API key instead"),
    h(
      "form",
      { onsubmit: saveKey },
      h("label", { for: "jellyfin-key" }, "API key"),
      apiKey,
      keyError,
      h("button", { type: "submit", class: "wide" }, "Save"),
    ),
  );
  const addressField = h(
    "div",
    {},
    h("label", { for: "jellyfin-url" }, "Jellyfin address"),
    address,
    muted("The address as seen from the server. Usually correct as it is."),
  );
  const user = h("select", { id: "jellyfin-user", onchange: () => void panel.act(() => api.saveJellyfin({ user: user.value })) });
  const userField = h("div", {}, h("label", { for: "jellyfin-user" }, "Follow the playback of"), user);

  const fillUsers = ({ users, user: chosen }: Jellyfin) => {
    const names = chosen && !users.includes(chosen) ? [chosen, ...users] : users;
    const options = chosen ? names : ["", ...names];
    if (JSON.stringify([...user.options].map((o) => o.value)) !== JSON.stringify(options))
      user.replaceChildren(...options.map((name) => h("option", { value: name, disabled: !name }, name || "Choose a user")));
    user.value = chosen ?? "";
  };

  const confirm = (value: boolean) => {
    confirming = value;
    panel.redraw();
  };

  /** How to drop a saved connection, or where it comes from when the app cannot. */
  const forget = (source: Jellyfin["source"]): Node | null => {
    if (source === "env") return muted("This connection comes from .env on the server. Change it there.");
    if (source !== "web") return null;
    if (!confirming) return h("button", { type: "button", class: "quiet", onclick: () => confirm(true) }, "Disconnect");
    return h(
      "div",
      {},
      h("p", {}, "Disconnect Jellyfin? The app will stop following the TV. Its key, named Spanglisher, stays in Jellyfin until you delete it under Dashboard > API Keys."),
      h(
        "div",
        { class: "row" },
        h("button", { type: "button", onclick: () => confirm(false) }, "Keep connected"),
        h("button", { type: "button", onclick: () => ((confirming = false), void panel.act(api.jellyfinDisconnect)) }, "Yes, disconnect"),
      ),
    );
  };

  const pair = (label: string) =>
    h("button", { type: "button", class: "primary wide", onclick: () => ((keyError.textContent = ""), void panel.act(() => api.jellyfinPair(typedUrl()))) }, label);
  const cancel = () => h("button", { type: "button", class: "wide", onclick: () => void panel.act(api.jellyfinCancel) }, "Cancel");

  function draw(data: Jellyfin): string {
    const view = jellyfinView(data);
    const { pairing, media, source, configured, reason } = data;
    if (!edited) address.value = data.url;
    fillUsers(data);
    const warning = media.ok === false ? media.detail : null;
    part.show(JSON.stringify([view, confirming, source, configured, reason, warning, pairing?.code, pairing?.error]), () => {
      if (view === "starting") return [muted("Starting Quick Connect…"), cancel()];
      if (view === "checking") return [muted("Checking…")];
      if (view === "waiting") {
        const code = h("code", { class: "code" }, pairing!.code!);
        return [
          h("p", {}, "In Jellyfin, signed in as an administrator, open your profile > Quick Connect and enter this code."),
          code,
          copyButton(code, "Copy code"),
          cancel(),
        ];
      }
      if (view === "connected")
        return [
          h("p", {}, h("span", { class: "tag ok" }, "Connected")),
          userField,
          warning ? h("p", { class: "warning" }, warning) : null,
          forget(source),
        ];
      return [
        configured ? h("p", {}, h("span", { class: "tag warn" }, "Not connected")) : null,
        configured && reason ? muted(reason) : null,
        view === "failed" ? h("p", { class: "error" }, pairing!.error || "Quick Connect failed.") : null,
        addressField,
        pair(view === "failed" ? "Try again" : "Connect with Quick Connect"),
        useKey,
        configured ? forget(source) : null,
      ];
    });
    const said = {
      starting: "starting Quick Connect",
      waiting: "enter the code in Jellyfin",
      checking: "",
      connected: "connected",
      failed: `Quick Connect failed. ${pairing?.error ?? ""}`,
      setup: "not connected",
    }[view];
    return said && `Jellyfin: ${said}`;
  }

  const panel = livePanel<Jellyfin>(
    {
      get: api.jellyfin,
      pollMs: jellyfinPollMs,
      draw,
      onData: (data) => {
        onStatus?.(data);
        if (jellyfinView(data) !== "connected") return void (confirming = false);
        // Done with the fields: the next time they start from the server's values.
        edited = false;
        apiKey.value = keyError.textContent = "";
        useKey.open = false;
      },
    },
    "llm jellyfin",
    part.element,
  );
  return panel;
}
