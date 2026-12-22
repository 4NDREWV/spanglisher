export type Level = "A1" | "A1.5" | "A2" | "B1" | "B2";
export type Help = "less" | "default" | "more";
export type EnglishMode = "always" | "tap" | "hidden";

export interface Settings {
  level: Level;
  help: Help;
  offset_ms: number;
  english_mode: EnglishMode;
  onboarded: boolean;
}

export interface Health {
  ok: boolean;
  lexicon: unknown;
  lexicon_status?: LexiconStatus;
  lexicon_error?: string | null;
  codex: { available: boolean; reason: string | null };
  jellyfin: { configured: boolean; connected: boolean; reason: string | null };
}

export type LexiconStatus = "ready" | "building" | "missing" | "failed";

export type LlmChoice = "auto" | "codex" | "claude" | "dictionary";

export interface LoginState {
  state: "starting" | "waiting" | "done" | "failed";
  url: string | null;
  code: string | null;
  expires_in_s: number | null;
  error: string | null;
}

export interface Engine {
  installed: boolean;
  logged_in: boolean;
  checking: boolean;
  reason: string | null;
}

export interface Llm {
  choice: LlmChoice;
  active: "codex" | "claude" | null;
  codex: Engine & { login: LoginState | null };
  claude: Engine & { command: string };
}

export interface Jellyfin {
  configured: boolean;
  connected: boolean;
  checking: boolean;
  reason: string | null;
  url: string;
  user: string | null;
  users: string[];
  source: "env" | "web" | null;
  media: { ok: boolean | null; detail: string | null };
  pairing: null | { state: "waiting" | "done" | "failed"; code: string | null; error: string | null };
}

export type Status = "new" | "queued" | "analyzing" | "ready" | "error";

export interface Episode {
  id: string;
  title: string;
  series: string | null;
  season: number | null;
  episode: number | null;
  status: Status;
  error: string | null;
  progress: unknown;
  watched: boolean;
  translated: boolean;
  viewable?: boolean;
}

export interface Token {
  i: number;
  text: string;
  start: number;
  end: number;
  is_word: boolean;
}

export interface Unit {
  id: string;
  cue_id: number;
  token_start: number;
  token_end: number;
  surface: string;
  key: string;
  en_span: [number, number] | null;
  glossed: boolean;
  shown_gloss: string | null;
  infinitive: string | null;
  p_known: number;
}

export interface Cue {
  id: number;
  start_ms: number;
  end_ms: number;
  es: string;
  en: string;
  tokens: Token[];
  units: Unit[];
}

export interface View {
  episode: { id: string; title: string; series: string | null; season: number | null; episode: number | null };
  forecast: { text?: string } | null;
  analysis: { warnings?: string[] } | null;
  cues: Cue[];
}

export interface Playback {
  connected: boolean;
  episode_id: string | null;
  title: string | null;
  session_id: string | null;
  device: string | null;
  can_control: boolean;
  paused: boolean;
  position_ms: number | null;
  server_time_ms: number;
  reason: string | null;
}

export type TapAction = "knew" | "didnt_know" | "review" | "stop" | "reset";

export interface Word {
  surface: string;
  lemma: string;
  pos: string;
  dictionary_form: string;
  verb_form: string | null;
  gloss: string;
  senses: { gloss: string; tags: string[] }[];
  p_known: number;
  status: "learning" | "known" | "review";
}

export interface QuizItem {
  item_id: number | string;
  format: "choice" | "self_rating" | "infinitive";
  word: string;
  sentence: string;
  highlight: [number, number] | null;
  choices: string[];
}

export interface Quiz {
  quiz_id: string;
  kind: "post" | "warmup" | "placement";
  items: QuizItem[];
}

export interface QuizResult {
  score: number;
  total: number;
  moved: { word: string; direction: "up" | "down"; text: string }[];
  theta_before: number;
  theta_after: number;
  results: { item_id: number | string; correct: boolean; answer: number }[];
}
