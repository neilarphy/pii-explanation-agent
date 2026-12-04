import { useEffect, useState } from "react";
import { api, ApiError, type MetricChart, type Metrics } from "../api";
import { useCrumbs } from "../App";

const STATUS = {
  measured: "измерено",
  caveat: "с оговоркой",
  pending: "в работе",
};

export function QualityPage() {
  useCrumbs([{ label: "Разбор срабатываний" }, { label: "Качество агента" }]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .metrics()
      .then(setMetrics)
      .catch((e: ApiError) => setError(e.message));
  }, []);

  return (
    <main className="page">
      <section className="card">
        <div className="card-head" style={{ marginBottom: 6 }}>
          <h2>Качество агента</h2>
          {metrics && (
            <span className="tag">обновлено {new Date(metrics.updated).toLocaleDateString("ru-RU")}</span>
          )}
        </div>
        <p className="muted" style={{ margin: 0, maxWidth: "76ch" }}>
          Итог — один прогон замороженного агента на отложенном наборе test-v1, рядом цифры разработки на детекторе
          v5. «С оговоркой» значит, что цифру стоит читать вместе с пояснением: например, ее ставит LLM-судья, которого
          сверили с людьми только по вердикту.
        </p>
        {error && (
          <p className="notice error" style={{ marginTop: 14 }}>
            {error}
          </p>
        )}
      </section>
      {metrics?.charts && metrics.charts.length > 0 && (
        <div className="chart-grid">
          {metrics.charts.map((c) => (
            <BarChart chart={c} key={c.title} />
          ))}
        </div>
      )}
      {metrics?.groups.map((g) => (
        <section className="card" key={g.title}>
          <div className="card-head" style={{ marginBottom: 4 }}>
            <h2>{g.title}</h2>
          </div>
          <p className="muted" style={{ margin: "0 0 16px", maxWidth: "76ch" }}>
            {g.note}
          </p>
          <div className="q-grid">
            {g.items.map((m) => (
              <div className="q-item" data-status={m.status} key={m.label}>
                <div className="q-value">{m.value}</div>
                <div className="q-label">{m.label}</div>
                {m.detail && <div className="q-detail">{m.detail}</div>}
                <div className="q-foot">
                  <span className="tag">{STATUS[m.status]}</span>
                  <span className="tag mono">{m.source}</span>
                </div>
              </div>
            ))}
          </div>
        </section>
      ))}
    </main>
  );
}

/** Горизонтальные столбики от нуля: строка — вариант или набор, столбик — серия. Агент — цветом бренда. */
function BarChart({ chart }: { chart: MetricChart }) {
  const legend = chart.series.length > 1;
  return (
    <section className={legend ? "card chart-card wide" : "card chart-card"}>
      <div className="card-head" style={{ marginBottom: 4 }}>
        <h2>{chart.title}</h2>
      </div>
      <p className="muted" style={{ margin: "0 0 14px", maxWidth: "76ch" }}>
        {chart.note}
      </p>
      {legend && (
        <div className="chart-legend">
          {chart.series.map((name, i) => (
            <span key={name}>
              <i className={i === chart.series.length - 1 ? "sw main" : "sw"} />
              {name}
            </span>
          ))}
        </div>
      )}
      <div className="chart-rows" role="table" aria-label={chart.title}>
        {chart.rows.map((r) => (
          <div className="chart-row" role="row" key={r.label}>
            <div className="chart-label" role="rowheader">
              <span>{r.label}</span>
              <small>{r.sub}</small>
            </div>
            <div className="chart-bars">
              {r.bars.map((b, i) => (
                <div
                  className="chart-bar"
                  role="cell"
                  key={i}
                  title={`${chart.series[i] ?? ""}: ${b.text}, ${b.detail}`}
                >
                  <div className="chart-track">
                    <div className={b.main ? "chart-fill main" : "chart-fill"} style={{ width: `${b.value}%` }} />
                  </div>
                  <span className={b.main ? "chart-value main" : "chart-value"}>{b.text}</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
      <div className="q-foot">
        <span className="tag mono">{chart.source}</span>
      </div>
    </section>
  );
}
