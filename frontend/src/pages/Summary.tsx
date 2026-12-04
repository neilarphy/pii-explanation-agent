import { Database, DownloadSimple } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, type Summary } from "../api";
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

export function SummaryPage() {
  useCrumbs([{ label: "Разбор срабатываний" }, { label: "Сводка для детектора" }]);
  const [datasets, setDatasets] = useState<{ name: string; sessions: number }[]>([]);
  const [dataset, setDataset] = useState("");
  const [summary, setSummary] = useState<Summary | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .datasets()
      .then((ds) => {
        setDatasets(ds);
        setDataset((d) => d || ds.find((x) => x.name === "redmadrobot")?.name || ds[0]?.name || "");
      })
      .catch((e: ApiError) => setError(e.message));
  }, []);

  const build = async () => {
    setBusy(true);
    setError(null);
    try {
      setSummary(await api.summary({ dataset }));
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="page">
      <section className="card">
        <div className="card-head" style={{ marginBottom: 6 }}>
          <h2>Сводка для детектора</h2>
        </div>
        <p className="muted" style={{ margin: "0 0 16px", maxWidth: "72ch" }}>
          Повторяющиеся ошибки детектора по всем разобранным находкам набора: кто ошибся, сколько раз и что агент
          предлагает поправить, с примерами и строками для тестов. Собирается кодом, без LLM. Сводку можно скачать в
          markdown — например, отдать задачей в Claude Code или завести тикет.
        </p>
        <div className="quick">
          <label className="field" style={{ minWidth: 320 }}>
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
          <button className="btn btn-primary" style={{ height: 44 }} onClick={build} disabled={!dataset || busy}>
            {busy ? "Собираю" : "Собрать сводку"}
          </button>
          {summary && (
            <button className="btn" style={{ height: 44 }} onClick={() => saveMarkdown(summary)}>
              <DownloadSimple size={16} /> Скачать сводку .md
            </button>
          )}
        </div>
        {error && (
          <p className="notice error" style={{ marginTop: 14 }}>
            {error}
          </p>
        )}
      </section>

      {summary && (
        <>
          <section className="card">
            <div className="card-head">
              <h2>Проблемы детектора</h2>
              <span className="tag">повторяются в нескольких сессиях</span>
              <span className="muted end">
                Сессий {summary.session_ids.length}, разобранных находок {summary.explained}
              </span>
            </div>
            {summary.issues.length === 0 ? (
              <p className="empty">
                Повторяющихся ошибок детектора нет. Разберите больше находок на странице сессии, чтобы сводка стала
                полнее.
              </p>
            ) : (
              summary.issues.map((issue, i) => {
                const rec = summary.recommendations[i];
                return (
                  <article className="issue" key={issue.title}>
                    <div className="issue-count" aria-label={`${issue.count} случаев`}>
                      {issue.count}
                    </div>
                    <div>
                      <h3>{issue.title}</h3>
                      {rec && (
                        <div className="block rec">
                          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                            <span className="tag tag-pill">{REC_KIND[rec.kind]}</span>
                            <span className="rec-target">{rec.target}</span>
                          </div>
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
                  </article>
                );
              })
            )}
          </section>
          <section className="card">
            <div className="card-head">
              <h2>Сводка в markdown</h2>
              <span className="tag">markdown</span>
            </div>
            <div className="block">
              <pre className="md">{summary.markdown}</pre>
            </div>
          </section>
        </>
      )}
    </main>
  );
}
