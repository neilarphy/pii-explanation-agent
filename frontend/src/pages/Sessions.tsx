import { CaretLeft, CaretRight, Database, MagnifyingGlass, X } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, ApiError, type SessionItem, type Stats, type Verdict } from "../api";
import { useCrumbs } from "../App";
import { DATASET_NOTE, DATASET_TONE, datasetName, VERDICT, VERDICT_TONE } from "../labels";

const PAGE = 20;
const ORDER: Verdict[] = ["missed_pii", "false_positive", "uncertain", "true_pii", "no_issue"];
const QUICK: { value: string; label: string; tone: string }[] = [
  { value: "errors", label: "Детектор ошибся", tone: "warn" },
  { value: "missed_pii", label: "Пропуски", tone: "missed" },
  { value: "false_positive", label: "Ложные срабатывания", tone: "fp" },
  { value: "uncertain", label: "Агент не уверен", tone: "unsure" },
  { value: "unexplained", label: "Есть неразобранные", tone: "none" },
];

function Counts({ item, cases }: { item: SessionItem; cases: number }) {
  if (cases === 0) return <span className="muted">нет</span>;
  const rest = cases - item.explained;
  return (
    <span className="counts">
      {ORDER.filter((v) => item.verdicts[v]).map((v) => (
        <span className="tag" data-tone={VERDICT_TONE[v]} key={v} title={VERDICT[v].label}>
          {VERDICT[v].short} {item.verdicts[v]}
        </span>
      ))}
      {rest > 0 && <span className="tag">не разобрано {rest}</span>}
    </span>
  );
}

const BAR_ORDER: Verdict[] = ["missed_pii", "false_positive", "uncertain", "true_pii", "no_issue"];
const TOP_TYPES = 10;

function n(x: number): string {
  return x.toLocaleString("ru-RU");
}

function pct(part: number, whole: number): string {
  return whole ? `${Math.round((part / whole) * 100)}%` : "0%";
}

/** Итог сверху — та же полоска, что у типов, только по всем находкам и с подписями частей. */
function TotalBar({ stats }: { stats: Stats }) {
  const v = stats.verdicts;
  const rest = stats.cases - stats.explained;
  const cols = [stats.explained && `minmax(220px, ${stats.explained}fr)`, rest && `minmax(170px, ${rest}fr)`]
    .filter(Boolean)
    .join(" ");
  return (
    <div className="total" style={{ gridTemplateColumns: cols }}>
      {stats.explained > 0 && (
        <span className="bar-track">
          {BAR_ORDER.filter((x) => v[x]).map((x) => (
            <i key={x} data-v={x} style={{ width: `${((v[x] ?? 0) / stats.explained) * 100}%` }} />
          ))}
        </span>
      )}
      {rest > 0 && (
        <span className="bar-track">
          <i data-v="none" style={{ width: "100%" }} />
        </span>
      )}
      {stats.explained > 0 && (
        <div className="bracket" data-tone="blue">
          <b>
            Разобрано агентом {n(stats.explained)} <span>({pct(stats.explained, stats.cases)})</span>
          </b>
          <div className="bar-legend">
            {BAR_ORDER.filter((x) => v[x]).map((x) => (
              <span key={x}>
                <span className="swatch" data-v={x} />
                {VERDICT[x].label} <b>{n(v[x] ?? 0)}</b>
              </span>
            ))}
          </div>
        </div>
      )}
      {rest > 0 && (
        <div className="bracket">
          <b>
            Не разобрано {n(rest)} <span>({pct(rest, stats.cases)})</span>
          </b>
          <div className="bar-legend">
            <span>
              <span className="swatch" data-v="none" />
              агент их еще не видел
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

/** Полоска на тип = все его находки: цвет — вердикт агента, пустая рамка — не разобрано. Строки складываются в итог. */
function TypesChart({ stats, dataset }: { stats: Stats; dataset: string }) {
  const rows = stats.by_type.slice(0, TOP_TYPES);
  const rest = stats.by_type.slice(TOP_TYPES);
  const max = Math.max(1, ...rows.map((r) => r.cases));
  const v = stats.verdicts;
  const errors = (v.false_positive ?? 0) + (v.missed_pii ?? 0);
  const notes = (dataset ? [dataset] : Object.keys(DATASET_NOTE)).filter((d) => DATASET_NOTE[d]);
  return (
    <section className="card" aria-label="Находки по типам">
      <div className="stats-head">
        <div>
          <div className="card-head" style={{ marginBottom: 4 }}>
            <h2>Находки детектора по типам</h2>
            <span className="tag" data-tone={dataset ? DATASET_TONE[dataset] : undefined}>
              {dataset ? datasetName(dataset) : "все наборы"}
            </span>
          </div>
          <span className="muted">
            {n(stats.cases)} находок в {n(stats.sessions)} сессиях. Цвет — вердикт агента
            {stats.cases > stats.explained ? ", пустая рамка — еще не разобрано." : "."}
          </span>
        </div>
        <div className="stat-boxes">
          <div className="stat" data-tone="warn">
            <small>Детектор ошибся</small>
            <b>{n(errors)}</b>
            <em>
              из {n(stats.explained)} разобранных ({pct(errors, stats.explained)})
            </em>
          </div>
        </div>
      </div>
      {rows.length === 0 ? (
        <p className="empty">Находок нет.</p>
      ) : (
        <>
          <TotalBar stats={stats} />
          {notes.length > 0 && (
            <div className="notes">
              {notes.map((d) => (
                <p key={d}>
                  <span className="tag" data-tone={DATASET_TONE[d]}>
                    {datasetName(d)}
                  </span>
                  {DATASET_NOTE[d]}
                </p>
              ))}
            </div>
          )}
          <div className="bars">
            <div className="bar-row bar-head">
              <span>Тип</span>
              <span>Находки типа</span>
              <span className="n">Разобрано</span>
              <span className="n">Ошибок</span>
            </div>
            {rows.map((r) => (
              <div
                className="bar-row"
                key={r.type}
                title={[
                  `${r.type}: находок ${r.cases}, разобрано ${r.explained}`,
                  ...BAR_ORDER.filter((x) => r.verdicts[x]).map((x) => `${VERDICT[x].label}: ${r.verdicts[x]}`),
                ].join("\n")}
              >
                <span className="mono">{r.type}</span>
                <span className="bar-track" style={{ width: `${(r.cases / max) * 100}%` }}>
                  {BAR_ORDER.filter((x) => r.verdicts[x]).map((x) => (
                    <i key={x} data-v={x} style={{ width: `${((r.verdicts[x] ?? 0) / r.cases) * 100}%` }} />
                  ))}
                  {r.unexplained > 0 && <i data-v="none" style={{ width: `${(r.unexplained / r.cases) * 100}%` }} />}
                </span>
                <span className="n">
                  {n(r.explained)} из {n(r.cases)}
                </span>
                <span className="n">
                  <b data-tone={r.errors ? "warn" : undefined}>{n(r.errors)}</b>
                </span>
              </div>
            ))}
          </div>
          {rest.length > 0 && (
            <p className="muted" style={{ margin: "10px 0 0", fontSize: 13.5 }}>
              Еще {rest.length} типов: находок {n(rest.reduce((s, r) => s + r.cases, 0))}, ошибок{" "}
              {n(rest.reduce((s, r) => s + r.errors, 0))}.
            </p>
          )}
        </>
      )}
    </section>
  );
}

export function SessionsPage() {
  useCrumbs([{ label: "Разбор срабатываний" }, { label: "Сессии" }]);
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const dataset = params.get("dataset") ?? "";
  const has = params.get("has") ?? "";
  const q = params.get("q") ?? "";
  const offset = Number(params.get("offset") ?? 0);

  const [datasets, setDatasets] = useState<{ name: string; sessions: number }[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [data, setData] = useState<{ total: number; items: SessionItem[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState(q);

  useEffect(() => {
    api.datasets().then(setDatasets).catch(() => setDatasets([]));
  }, []);

  useEffect(() => {
    api.stats(dataset || undefined).then(setStats).catch(() => setStats(null));
  }, [dataset]);

  useEffect(() => {
    setData(null);
    setError(null);
    api
      .sessions({ dataset, has, q, limit: PAGE, offset })
      .then(setData)
      .catch((e: ApiError) => setError(e.message));
  }, [dataset, has, q, offset]);

  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    next.delete("offset");
    setParams(next);
  };

  const active = [
    dataset && { key: "dataset", label: `Набор: ${datasetName(dataset)}` },
    has && { key: "has", label: QUICK.find((x) => x.value === has)?.label ?? has },
    q && { key: "q", label: `Поиск: ${q}` },
  ].filter(Boolean) as { key: string; label: string }[];

  return (
    <main className="page">
      <section className="card" aria-label="Фильтры">
        <div className="quick">
          <span className="label">Быстрые фильтры</span>
          {QUICK.map((s) => (
            <button
              key={s.value}
              className="chip"
              aria-pressed={has === s.value}
              onClick={() => set("has", has === s.value ? "" : s.value)}
            >
              <span className="dot" data-tone={s.tone} />
              {s.label}
            </button>
          ))}
        </div>
        <div className="filters-grid">
          <label className="field">
            <Database size={16} />
            <span>Набор</span>
            <select value={dataset} onChange={(e) => set("dataset", e.target.value)}>
              <option value="">Все</option>
              {datasets.map((d) => (
                <option key={d.name} value={d.name}>
                  {datasetName(d.name)} ({d.sessions})
                </option>
              ))}
            </select>
          </label>
          <form
            className="field"
            onSubmit={(e) => {
              e.preventDefault();
              set("q", query.trim());
            }}
          >
            <MagnifyingGlass size={16} />
            <input
              aria-label="Поиск по тексту переписки и id сессии"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Поиск по тексту переписки и id"
            />
          </form>
        </div>
        {active.length > 0 && (
          <div className="active-row">
            <span className="label">Активные условия</span>
            {active.map((a) => (
              <span className="active-chip" key={a.key}>
                {a.label}
                <button aria-label={`Убрать условие ${a.label}`} onClick={() => (a.key === "q" && setQuery(""), set(a.key, ""))}>
                  <X size={12} weight="bold" />
                </button>
              </span>
            ))}
            <button
              className="btn btn-ghost"
              onClick={() => {
                setQuery("");
                setParams(new URLSearchParams());
              }}
            >
              Сбросить
            </button>
          </div>
        )}
      </section>

      {stats && <TypesChart stats={stats} dataset={dataset} />}

      <section className="card" aria-label="Сессии" aria-live="polite">
        <div className="card-head">
          <h2>Записи</h2>
          {data && (
            <span className="muted">
              Показано {data.items.length} из {data.total}
            </span>
          )}
        </div>
        {error && <p className="notice error">{error}</p>}
        {!data && !error && (
          <div className="skeleton">
            <i />
            <i />
            <i />
            <i />
          </div>
        )}
        {data && data.items.length === 0 && (
          <div className="empty">Под эти условия сессий нет. Уберите одно из условий или нажмите «Сбросить».</div>
        )}
        {data && data.items.length > 0 && (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID сессии</th>
                    <th className="hide-mid">Набор</th>
                    <th className="hide-narrow">Переписка</th>
                    <th>Вердикты агента</th>
                    <th className="num">Разобрано</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((s) => {
                    const cases = s.cases.entity + s.cases.rejected + s.cases.scan;
                    const open = () => navigate(`/sessions/${encodeURIComponent(s.id)}`);
                    return (
                      <tr
                        key={s.id}
                        className="clickable"
                        tabIndex={0}
                        onClick={open}
                        onKeyDown={(e) => e.key === "Enter" && open()}
                      >
                        <td className="mono">{s.id}</td>
                        <td className="hide-mid">
                          <span className="tag" data-tone={DATASET_TONE[s.dataset]}>
                            {datasetName(s.dataset)}
                          </span>
                        </td>
                        <td className="hide-narrow">
                          <div className="preview">{s.preview}</div>
                        </td>
                        <td>
                          <Counts item={s} cases={cases} />
                        </td>
                        <td className="num">{cases === 0 ? "нет находок" : `${s.explained} из ${cases}`}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="pager">
              <span>
                Страница {Math.floor(offset / PAGE) + 1} из {Math.max(1, Math.ceil(data.total / PAGE))}
              </span>
              <span className="btns">
                <button
                  className="icon-btn"
                  aria-label="Предыдущая страница"
                  disabled={offset === 0}
                  onClick={() => setParams((p) => (p.set("offset", String(Math.max(0, offset - PAGE))), p))}
                >
                  <CaretLeft size={16} />
                </button>
                <button
                  className="icon-btn"
                  aria-label="Следующая страница"
                  disabled={offset + PAGE >= data.total}
                  onClick={() => setParams((p) => (p.set("offset", String(offset + PAGE)), p))}
                >
                  <CaretRight size={16} />
                </button>
              </span>
            </div>
          </>
        )}
      </section>
    </main>
  );
}
