import { CaretRight, Check, Copy, Database, DownloadSimple } from "@phosphor-icons/react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, type Recommendation, type Summary, type SummaryIssue } from "../api";
import { useCrumbs } from "../App";
import { datasetName, REC_KIND } from "../labels";

/** Текст сводки уже пришел с ответом API: сохраняем его сами, ссылка на .md не передала бы токен. */
function saveMarkdown(summary: Summary) {
  const url = URL.createObjectURL(new Blob([summary.markdown], { type: "text/markdown;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `summary-${summary.id}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

type Kind = "fp" | "missed";

/** Заголовок проблемы из API: «адресат: ложные срабатывания ТИП» или «адресат: пропуски ТИП». */
function parseIssue(issue: SummaryIssue) {
  const cut = issue.title.indexOf(": ");
  const target = cut > 0 ? issue.title.slice(0, cut) : issue.title;
  const rest = cut > 0 ? issue.title.slice(cut + 2) : "";
  const kind: Kind = rest.startsWith("пропуск") ? "missed" : "fp";
  const type = rest.replace(/^(ложные срабатывания|пропуски)\s*/, "");
  return { target, kind, type };
}

const KIND_LABEL: Record<Kind, string> = { fp: "Ложные срабатывания", missed: "Пропуски" };

export function SummaryPage() {
  useCrumbs([{ label: "Разбор срабатываний" }, { label: "Сводка для детектора" }]);
  const [datasets, setDatasets] = useState<{ name: string; sessions: number }[]>([]);
  const [dataset, setDataset] = useState("");
  const [summary, setSummary] = useState<Summary | null>(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .datasets()
      .then((ds) => {
        setDatasets(ds);
        setDataset((d) => d || ds.find((x) => x.name === "test-v1")?.name || ds[0]?.name || "");
      })
      .catch((e: ApiError) => setError(e.message));
  }, []);

  // сводка собирается кодом за доли секунды, поэтому строим ее сразу при выборе набора
  useEffect(() => {
    if (!dataset) return;
    let alive = true;
    setBusy(true);
    setError(null);
    api
      .summary({ dataset })
      .then((s) => alive && setSummary(s))
      .catch((e: ApiError) => alive && setError(e.message))
      .finally(() => alive && setBusy(false));
    return () => {
      alive = false;
    };
  }, [dataset]);

  const view = useMemo(() => {
    if (!summary) return null;
    const issues = summary.issues.map((issue, i) => ({
      issue,
      rec: summary.recommendations[i] as Recommendation | undefined,
      ...parseIssue(issue),
    }));
    const total = { fp: 0, missed: 0 };
    const byTarget = new Map<string, { fp: number; missed: number }>();
    for (const it of issues) {
      total[it.kind] += it.issue.count;
      const t = byTarget.get(it.target) ?? { fp: 0, missed: 0 };
      t[it.kind] += it.issue.count;
      byTarget.set(it.target, t);
    }
    const targets = [...byTarget.entries()]
      .map(([target, c]) => ({ target, ...c, sum: c.fp + c.missed }))
      .sort((a, b) => b.sum - a.sum);
    const maxCount = Math.max(1, ...issues.map((it) => it.issue.count));
    return { issues, total, targets, maxCount, maxTarget: Math.max(1, ...targets.map((t) => t.sum)) };
  }, [summary]);

  const copy = async () => {
    if (!summary) return;
    try {
      await navigator.clipboard.writeText(summary.markdown);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setError("Браузер не дал скопировать текст: скачайте сводку файлом.");
    }
  };

  return (
    <main className="page">
      <section className="card sum-head">
        <div>
          <h2 style={{ margin: 0 }}>Сводка для детектора</h2>
          <p className="muted" style={{ margin: "6px 0 0", maxWidth: "70ch" }}>
            Повторяющиеся ошибки детектора по разобранным находкам набора и правки, которые предлагает агент. Собирается
            кодом, без LLM.
          </p>
        </div>
        <label className="field" style={{ minWidth: 300 }}>
          <Database size={16} />
          <span>Набор</span>
          <select value={dataset} onChange={(e) => setDataset(e.target.value)}>
            {datasets.map((d) => (
              <option key={d.name} value={d.name}>
                {datasetName(d.name)} ({d.sessions})
              </option>
            ))}
          </select>
        </label>
      </section>

      {error && <p className="notice error">{error}</p>}
      {busy && !summary && <p className="muted">Собираю сводку…</p>}

      {summary && view && (
        <>
          <div className="kpi-row sum-kpis" aria-busy={busy}>
            <div className="kpi">
              <div className="kpi-value">{summary.session_ids.length}</div>
              <div className="kpi-label">сессий в наборе</div>
              <div className="kpi-detail">разобрано находок: {summary.explained}</div>
            </div>
            <div className="kpi">
              <div className="kpi-value">{summary.issues.length}</div>
              <div className="kpi-label">повторяющихся проблем</div>
              <div className="kpi-detail">в них находок: {view.total.fp + view.total.missed}</div>
            </div>
            <div className="kpi tone-fp">
              <div className="kpi-value">{view.total.fp}</div>
              <div className="kpi-label">ложных срабатываний</div>
              <div className="kpi-detail">в повторяющихся проблемах: маска лишняя</div>
            </div>
            <div className="kpi tone-missed">
              <div className="kpi-value">{view.total.missed}</div>
              <div className="kpi-label">пропусков</div>
              <div className="kpi-detail">в повторяющихся проблемах: ПДн без маски</div>
            </div>
          </div>

          {view.targets.length > 0 && (
            <section className="card">
              <div className="card-head" style={{ marginBottom: 4 }}>
                <h2>Кому и что править</h2>
              </div>
              <p className="muted" style={{ margin: "0 0 12px" }}>
                Адресат правки — правило профиля или модель детектора; длина — число находок в повторяющихся проблемах.
              </p>
              <div className="chart-legend">
                <span>
                  <i className="sw tone-fp" />
                  Ложные срабатывания
                </span>
                <span>
                  <i className="sw tone-missed" />
                  Пропуски
                </span>
              </div>
              <div className="chart-rows">
                {view.targets.slice(0, 8).map((t) => (
                  <div className="chart-row" key={t.target} title={`${t.target}: ложных ${t.fp}, пропусков ${t.missed}`}>
                    <div className="chart-label">
                      <span className="mono sum-target">{t.target}</span>
                    </div>
                    <div className="chart-bar">
                      <div className="chart-track stack">
                        <div className="seg fp" style={{ width: `${(t.fp * 100) / view.maxTarget}%` }} />
                        <div className="seg missed" style={{ width: `${(t.missed * 100) / view.maxTarget}%` }} />
                      </div>
                      <span className="chart-value main">{t.sum}</span>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}

          <div className="sum-grid">
            <section className="card">
              <div className="card-head" style={{ marginBottom: 6 }}>
                <h2>Проблемы и правки</h2>
                <span className="muted end">нажмите, чтобы раскрыть</span>
              </div>
              {view.issues.length === 0 ? (
                <p className="empty">
                  Повторяющихся ошибок детектора нет. Разберите больше находок на странице сессии, чтобы сводка стала
                  полнее.
                </p>
              ) : (
                <div className="sum-list">
                  {view.issues.map(({ issue, rec, target, kind, type }) => (
                    <details className="sum-issue" key={issue.title}>
                      <summary>
                        <CaretRight size={14} className="caret" />
                        <span className={`sum-count ${kind}`}>{issue.count}</span>
                        <span className="sum-title">
                          <span className="sum-what">
                            <span className={`dot ${kind}`} />
                            {KIND_LABEL[kind]} <b>{type}</b>
                          </span>
                          <span className="mono sum-target">{target}</span>
                        </span>
                        {rec && <span className="tag tag-pill">{REC_KIND[rec.kind]}</span>}
                        <span className="sum-bar" aria-hidden="true">
                          <i className={kind} style={{ width: `${(issue.count * 100) / view.maxCount}%` }} />
                        </span>
                      </summary>
                      <div className="sum-body">
                        {rec && (
                          <div className="block rec">
                            <span>{rec.change}</span>
                            <span className="muted" style={{ fontSize: 14 }}>
                              {rec.rationale}
                            </span>
                          </div>
                        )}
                        <div className="links">
                          <span className="muted">Примеры:</span>
                          {issue.example_session_ids.map((sid) => (
                            <Link key={sid} to={`/sessions/${encodeURIComponent(sid)}`} className="mono">
                              {sid}
                            </Link>
                          ))}
                        </div>
                      </div>
                    </details>
                  ))}
                </div>
              )}
            </section>

            <section className="card sum-md">
              <div className="card-head" style={{ marginBottom: 8 }}>
                <h2>Сводка в markdown</h2>
              </div>
              <p className="muted" style={{ margin: "0 0 12px", fontSize: 14 }}>
                Готовая задача: отдать в Claude Code, завести тикет или приложить к отчету.
              </p>
              <div className="quick" style={{ marginBottom: 12 }}>
                <button className="btn btn-primary" onClick={() => saveMarkdown(summary)}>
                  <DownloadSimple size={16} /> Скачать .md
                </button>
                <button className="btn" onClick={copy}>
                  {copied ? <Check size={16} /> : <Copy size={16} />} {copied ? "Скопировано" : "Копировать"}
                </button>
              </div>
              <div className="block">
                <pre className="md">{summary.markdown}</pre>
              </div>
            </section>
          </div>
        </>
      )}
    </main>
  );
}
