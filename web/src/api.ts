import type { Episode, Health, Jellyfin, Llm, LlmChoice, Playback, Quiz, QuizResult, Settings, TapAction, View, Word } from "./types.ts";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(method: string, path: string, body?: unknown, keepalive = false): Promise<T> {
  const response = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(15000),
    keepalive,
  });
  if (!response.ok) {
    const detail = await response.json().then((d) => d?.detail, () => null);
    throw new ApiError(response.status, typeof detail === "string" ? detail : `Server error (${response.status})`);
  }
  const text = await response.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

const enc = encodeURIComponent;

export const api = {
  health: () => request<Health>("GET", "/api/health"),
  settings: () => request<Settings>("GET", "/api/settings"),
  saveSettings: (changes: Partial<Settings>) => request<Settings>("PUT", "/api/settings", changes, true),
  llm: () => request<Llm>("GET", "/api/llm"),
  saveLlmChoice: (choice: LlmChoice) => request<Llm>("PUT", "/api/llm", { choice }, true),
  codexLogin: () => request<Llm>("POST", "/api/llm/codex/login"),
  codexCancel: () => request<Llm>("DELETE", "/api/llm/codex/login"),
  codexLogout: () => request<Llm>("POST", "/api/llm/codex/logout"),
  jellyfin: () => request<Jellyfin>("GET", "/api/jellyfin"),
  jellyfinPair: (url: string) => request<Jellyfin>("POST", "/api/jellyfin/pair", { url }),
  jellyfinCancel: () => request<Jellyfin>("DELETE", "/api/jellyfin/pair"),
  saveJellyfin: (changes: { url?: string; api_key?: string; user?: string }) => request<Jellyfin>("PUT", "/api/jellyfin", changes),
  jellyfinDisconnect: () => request<Jellyfin>("DELETE", "/api/jellyfin"),
  episodes: () => request<Episode[]>("GET", "/api/episodes"),
  ingest: (id: string, force: boolean) => request("POST", `/api/episodes/${enc(id)}/ingest`, { force }),
  view: (id: string) => request<View>("GET", `/api/episodes/${enc(id)}/view`),
  playback: () => request<Playback>("GET", "/api/playback"),
  command: (command: "play" | "pause" | "seek", position_ms?: number) =>
    request<void>("POST", "/api/playback/command", { command, position_ms }),
  word: (episode: string, unit: string) => request<Word>("GET", `/api/word?episode_id=${enc(episode)}&unit_id=${enc(unit)}`),
  tap: (episode_id: string, unit_id: string, action: TapAction) =>
    request<void>("POST", "/api/taps", { episode_id, unit_id, action }),
  quiz: (episode: string, kind: "post" | "warmup") => request<Quiz>("GET", `/api/quiz/${enc(episode)}?kind=${kind}`),
  placement: () => request<Quiz>("GET", "/api/placement"),
  answers: (quizId: string, answers: { item_id: number | string; choice: number | null }[]) =>
    request<QuizResult>("POST", `/api/quiz/${enc(quizId)}/answers`, { answers }),
};

/** A short message for the user, whatever went wrong. */
export function errorText(error: unknown): string {
  return error instanceof ApiError ? error.message : "Can't reach the server.";
}
