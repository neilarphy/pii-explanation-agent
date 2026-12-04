export type Verdict = "true_pii" | "false_positive" | "missed_pii" | "uncertain" | "no_issue";
export type Kind = "entity" | "rejected" | "scan" | "llm";

export interface Candidate {
  id: string;
  type: string;
  source: "model" | "regex";
  decision: "accepted" | "rejected";
  reason: string;
  score: number | null;
  rule_id: string | null;
  raw_label?: string | null;
}

export interface Citation {
  turn: number;
  start: number;
  end: number;
  quote: string;
}

export interface Recommendation {
  kind: "threshold" | "pattern" | "allowlist" | "retrain" | "ticket";
  target: string;
  change: string;
  rationale: string;
}

export interface AgentAnswer {
  verdict: Verdict;
  category: "pii" | "sensitive" | "none";
  confidence: number;
  explanation: string;
  citations: Citation[];
  evidence: string[];
  note: string;
  recommendation: Recommendation | null;
}

export interface CaseResult {
  verdict: Verdict;
  answer: AgentAnswer | null;
  source: "demo" | "live" | "fail_open";
  model: string;
  cost_usd: number;
  seconds: number;
  llm_calls: number | null;
  created_at: string;
}

export interface Finding {
  id: string;
  kind: Kind;
  turn: number;
  start: number;
  end: number;
  text: string;
  type: string;
  entity_id: string | null;
  candidates: Candidate[];
  result: CaseResult | null;
}

export interface Message {
  turn: number;
  direction: "in" | "out";
  text: string;
}

export interface SessionDetail {
  id: string;
  dataset: string;
  messages: Message[];
  detector: {
    profile: string;
    model: { id: string; emit_threshold: number; accept_threshold: number };
    rules: { id: string; type: string }[];
  };
  cases: Finding[];
}

export interface SessionItem {
  id: string;
  dataset: string;
  turns: number;
  preview: string;
  cases: { entity: number; rejected: number; scan: number };
  explained: number;
  verdicts: Partial<Record<Verdict, number>>;
}

export interface SummaryIssue {
  title: string;
  count: number;
  example_session_ids: string[];
  example_entity_ids: string[];
}

export interface Summary {
  id: number;
  explained: number;
  session_ids: string[];
  issues: SummaryIssue[];
  recommendations: Recommendation[];
  markdown: string;
}

export interface Stats {
  sessions: number;
  cases: number;
  explained: number;
  verdicts: Partial<Record<Verdict, number>>;
  by_type: TypeStats[];
}

export interface TypeStats {
  type: string;
  cases: number;
  explained: number;
  unexplained: number;
  errors: number;
  verdicts: Partial<Record<Verdict, number>>;
}

export interface MetricItem {
  label: string;
  value: string;
  detail: string;
  source: string;
  status: "measured" | "caveat" | "pending";
}

export interface ChartBar {
  value: number; // длина столбика, 0–100
  text: string;
  main: boolean; // агент — цвет бренда
  detail: string;
}

interface ChartBase {
  title: string;
  note: string;
  source: string;
  wide?: boolean; // на всю ширину сетки
}

export interface BarChartData extends ChartBase {
  kind?: "bars";
  series: string[]; // по одному столбику на серию в каждой строке
  rows: { label: string; sub: string; bars: ChartBar[] }[];
}

export interface LinePoint {
  x: number; // индекс в подписях оси
  value: number;
  text: string;
  detail: string;
}

export interface LineChartData extends ChartBase {
  kind: "line";
  x: string[];
  min: number;
  max: number;
  series: { name: string; tone: string; dashed?: boolean; points: LinePoint[] }[];
}

export interface DumbbellData extends ChartBase {
  kind: "dumbbell";
  series: [string, string]; // до и после
  wideRight?: boolean; // справа длинная подпись вместо разницы
  min: number;
  max: number;
  rows: {
    label: string;
    a: number;
    b: number;
    aText: string;
    bText: string;
    delta: string;
    main: boolean;
    detail: string;
  }[];
}

export type MetricChart = BarChartData | LineChartData | DumbbellData;

export interface Metrics {
  updated: string;
  headline?: { value: string; label: string; detail: string }[];
  charts?: MetricChart[];
  groups: { title: string; note: string; items: MetricItem[] }[];
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

const TOKEN_KEY = "access-token";
/** API ответил 401: оболочка показывает окно ввода токена. */
export const AUTH_EVENT = "auth-required";

function token(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(value: string) {
  try {
    localStorage.setItem(TOKEN_KEY, value);
  } catch {
    /* без хранилища токен живет до перезагрузки */
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const t = token();
  if (t) headers.set("X-Access-Token", t);
  if (init.body) headers.set("Content-Type", "application/json");
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers });
  } catch {
    throw new ApiError(0, "Сервис не отвечает. Проверьте, что API запущен на порту 8100.");
  }
  if (res.status === 401) window.dispatchEvent(new Event(AUTH_EVENT));
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* тело не JSON */
    }
    throw new ApiError(res.status, String(detail));
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ ok: boolean; live_today: number; daily_limit: number }>("/api/health"),
  stats: (dataset?: string) => request<Stats>(`/api/stats${dataset ? `?dataset=${encodeURIComponent(dataset)}` : ""}`),
  datasets: () => request<{ name: string; sessions: number }[]>("/api/datasets"),
  sessions: (params: Record<string, string | number | undefined>) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") q.set(k, String(v));
    return request<{ total: number; items: SessionItem[] }>(`/api/sessions?${q}`);
  },
  session: (id: string) => request<SessionDetail>(`/api/sessions/${encodeURIComponent(id)}`),
  explain: (sessionId: string, caseId: string, force = false) =>
    request<Finding>(
      `/api/sessions/${encodeURIComponent(sessionId)}/cases/${encodeURIComponent(caseId)}/explain${force ? "?force=true" : ""}`,
      { method: "POST" },
    ),
  summary: (body: { dataset?: string; session_ids?: string[] }) =>
    request<Summary>("/api/summary", { method: "POST", body: JSON.stringify(body) }),
  metrics: () => request<Metrics>("/api/metrics"),
};
