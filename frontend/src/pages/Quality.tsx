import { useEffect, useState } from "react";
import { api, ApiError, type Metrics } from "../api";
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
