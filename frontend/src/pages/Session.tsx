import { ArrowLeft, CheckCircle, Info, Sparkle, Warning } from "@phosphor-icons/react";
import { useEffect, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, ApiError, type Citation, type Finding, type SessionDetail, type Verdict } from "../api";
import { useCrumbs } from "../App";
import { Inspector } from "../components/Inspector";
import { Legend, Transcript } from "../components/Transcript";
import { DATASET_TONE, datasetName, isError, KIND, KIND_TONE, VERDICT } from "../labels";

type Tab = "review" | "findings" | "detector";
const TABS: { id: Tab; label: string }[] = [
  { id: "review", label: "Разбор" },
  { id: "findings", label: "Находки" },
  { id: "detector", label: "Профиль детектора" },
];

function Banner({
  session,
  pending,
  batch,
  onExplainAll,
}: {
  session: SessionDetail;
  pending: number;
  batch: { done: number; total: number; error?: string } | null;
  onExplainAll: () => void;
}) {
  const counts = session.cases.reduce<Partial<Record<Verdict, number>>>((acc, c) => {
    if (c.result) acc[c.result.verdict] = (acc[c.result.verdict] ?? 0) + 1;
    return acc;
  }, {});
  const errors = (counts.false_positive ?? 0) + (counts.missed_pii ?? 0);
  const [tone, title, Icon] =
    errors > 0
      ? (["warn", "Агент нашел ошибки детектора", Warning] as const)
      : counts.uncertain
        ? (["warn", "Нужен человек: агент не уверен", Warning] as const)
        : pending > 0
          ? (["info", "Есть неразобранные находки", Info] as const)
          : session.cases.length === 0
            ? (["ok", "Детектор и поиск кодом ничего не нашли", CheckCircle] as const)
            : (["ok", "Детектор отработал верно", CheckCircle] as const);
  const shown: Verdict[] = ["false_positive", "missed_pii", "uncertain"];
  const running = !!batch && !batch.error;
  return (
    <div className="banner" data-tone={tone}>
      <span className="banner-icon">
        <Icon size={26} weight="bold" />
      </span>
      <div style={{ minWidth: 0 }}>
        <h3>{title}</h3>
        <div className="why">
          {errors > 0 || counts.uncertain ? "Вердикты агента:" : `Находок ${session.cases.length}, разобрано ${session.cases.length - pending}`}
          {shown
            .filter((v) => counts[v])
            .map((v) => (
              <span className="tag tag-pill" key={v}>
                {VERDICT[v].short} × {counts[v]}
              </span>
            ))}
          {batch?.error && <span style={{ color: "var(--v-missed)" }}>{batch.error}</span>}
        </div>
      </div>
      {pending > 0 && (
        <button className="btn btn-primary" style={{ marginLeft: "auto" }} disabled={running} onClick={onExplainAll}>
          <Sparkle size={16} weight="fill" />
          {running ? `Разбираю ${batch!.done} из ${batch!.total}` : `Объяснить неразобранные: ${pending}`}
        </button>
      )}
    </div>
  );
}

export function SessionPage({ onExplained }: { onExplained: () => void }) {
  const { id = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const [session, setSession] = useState<SessionDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [batch, setBatch] = useState<{ done: number; total: number; error?: string } | null>(null);
  const tab = (params.get("tab") as Tab) || "review";

  useCrumbs([
    { label: "Разбор срабатываний" },
    { label: "Сессии", to: "/" },
    { label: id, to: `/sessions/${encodeURIComponent(id)}`, mono: true },
    { label: TABS.find((t) => t.id === tab)?.label ?? "Разбор" },
  ]);

  useEffect(() => {
    setSession(null);
    setError(null);
    api
      .session(id)
      .then(setSession)
      .catch((e: ApiError) => setError(e.status === 404 ? "Такой сессии нет в базе." : e.message));
  }, [id]);

  const selectedId = params.get("case") ?? session?.cases.find(isError)?.id ?? session?.cases[0]?.id ?? null;
  const selected = session?.cases.find((c) => c.id === selectedId) ?? null;
  const citations = selected?.result?.answer?.citations ?? [];
  const pending = useMemo(() => session?.cases.filter((c) => !c.result) ?? [], [session]);

  const setParam = (key: string, value: string) =>
    setParams(
      (p) => {
        p.set(key, value);
        return p;
      },
      { replace: true },
    );
  const select = (caseId: string) => {
    setParam("case", caseId);
    if (tab !== "review") setParam("tab", "review");
  };

  const update = (f: Finding) => {
    setSession((s) => (s ? { ...s, cases: s.cases.map((c) => (c.id === f.id ? f : c)) } : s));
    onExplained();
  };

  const cite = (c: Citation) =>
    document.getElementById(`turn-${c.turn}`)?.scrollIntoView({ behavior: "smooth", block: "center" });

  const explainAll = async () => {
    if (!session) return;
    const queue = [...pending];
    setBatch({ done: 0, total: queue.length });
    let done = 0;
    const worker = async () => {
      for (let f = queue.shift(); f; f = queue.shift()) {
        try {
          update(await api.explain(session.id, f.id));
        } catch (e) {
          setBatch((b) => (b ? { ...b, error: (e as ApiError).message } : b));
          queue.length = 0;
        }
        done += 1;
        setBatch((b) => (b ? { ...b, done } : b));
      }
    };
    await Promise.all([worker(), worker()]);
    setBatch((b) => (b && !b.error ? null : b));
  };

  if (error)
    return (
      <main className="page">
        <div className="card">
          <p className="notice error">{error}</p>
          <p>
            <Link to="/">К списку сессий</Link>
          </p>
        </div>
      </main>
    );
  if (!session)
    return (
      <main className="page">
        <div className="card skeleton">
          <i />
          <i />
          <i />
          <i />
        </div>
      </main>
    );

  return (
    <main className="page">
      <section className="card">
        <div className="card-head" style={{ marginBottom: 6 }}>
          <span className="label">ID:</span>
          <Link to="/" className="back end">
            <ArrowLeft size={14} /> Назад к списку сессий
          </Link>
        </div>
        <h1>{session.id}</h1>
        <div className="counts" style={{ margin: "10px 0 18px" }}>
          <span className="tag" data-tone={DATASET_TONE[session.dataset]}>
            {datasetName(session.dataset)}
          </span>
          <span className="tag">реплик {session.messages.length}</span>
          <span className="tag">находок {session.cases.length}</span>
        </div>
        <Banner session={session} pending={pending.length} batch={batch} onExplainAll={explainAll} />
      </section>

      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button key={t.id} role="tab" aria-selected={tab === t.id} onClick={() => setParam("tab", t.id)}>
            {t.label}
          </button>
        ))}
      </div>

      {tab === "review" && (
        <div className="workspace">
          <section className="card">
            <div className="card-head">
              <h2>Переписка</h2>
            </div>
            <Transcript
              messages={session.messages}
              findings={session.cases}
              selected={selectedId}
              citations={citations}
              onSelect={select}
            />
            <Legend />
          </section>
          {selected ? (
            <Inspector key={selected.id} session={session} finding={selected} onResult={update} onCite={cite} />
          ) : (
            <section className="card empty">Детектор и поиск кодом ничего не нашли. Разбирать здесь нечего.</section>
          )}
        </div>
      )}

      {tab === "findings" && (
        <section className="card">
          <div className="card-head">
            <h2>Находки</h2>
            <span className="muted">{session.cases.length}</span>
          </div>
          {session.cases.length === 0 ? (
            <p className="empty">Находок нет.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Тип</th>
                    <th>Фрагмент</th>
                    <th className="hide-narrow">Решение детектора</th>
                    <th>Вердикт агента</th>
                  </tr>
                </thead>
                <tbody>
                  {session.cases.map((f) => (
                    <tr
                      key={f.id}
                      className="clickable"
                      tabIndex={0}
                      aria-selected={f.id === selectedId}
                      onClick={() => select(f.id)}
                      onKeyDown={(e) => e.key === "Enter" && select(f.id)}
                    >
                      <td>
                        <span className="tag mono">{f.type}</span>
                      </td>
                      <td style={{ overflowWrap: "anywhere" }}>{f.text}</td>
                      <td className="hide-narrow">
                        <span className="tag" data-tone={KIND_TONE[f.kind]}>
                          {KIND[f.kind]}
                        </span>
                      </td>
                      <td>
                        {f.result ? (
                          <span className="verdict-tag" data-v={f.result.verdict}>
                            {VERDICT[f.result.verdict].label}
                          </span>
                        ) : (
                          <span className="muted">не разобрано</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {tab === "detector" && (
        <section className="card">
          <div className="card-head">
            <h2>Профиль детектора</h2>
            <span className="tag mono">{session.detector.profile}</span>
          </div>
          <dl className="kv" style={{ marginBottom: 18 }}>
            <dt>Модель</dt>
            <dd className="mono">{session.detector.model.id}</dd>
            <dt>Порог выдачи</dt>
            <dd className="mono">{session.detector.model.emit_threshold}</dd>
            <dt>Порог принятия</dt>
            <dd className="mono">{session.detector.model.accept_threshold}</dd>
          </dl>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Правило</th>
                  <th>Тип</th>
                </tr>
              </thead>
              <tbody>
                {session.detector.rules.map((r) => (
                  <tr key={r.id}>
                    <td className="mono">{r.id}</td>
                    <td>
                      <span className="tag mono">{r.type}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </main>
  );
}
