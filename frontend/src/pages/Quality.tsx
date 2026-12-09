import { useEffect, useRef, useState } from "react";
import {
  api,
  ApiError,
  type BarChartData,
  type DumbbellData,
  type LineChartData,
  type MetricChart,
  type Metrics,
} from "../api";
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
          Итог — один прогон замороженного агента на отложенном наборе test-v1. Наведите на точку или столбик, чтобы
          увидеть доли в штуках; все цифры с пояснениями — внизу страницы.
        </p>
        {metrics?.headline && (
          <div className="kpi-row">
            {metrics.headline.map((k) => (
              <div className="kpi" key={k.label}>
                <div className="kpi-value">{k.value}</div>
                <div className="kpi-label">{k.label}</div>
                <div className="kpi-detail">{k.detail}</div>
              </div>
            ))}
          </div>
        )}
        {error && (
          <p className="notice error" style={{ marginTop: 14 }}>
            {error}
          </p>
        )}
      </section>
      {metrics?.charts && metrics.charts.length > 0 && (
        <div className="chart-grid">
          {metrics.charts.map((c) => (
            <ChartCard chart={c} key={c.title} />
          ))}
        </div>
      )}
      {metrics && metrics.groups.length > 0 && (
        <details className="card q-all">
          <summary>
            <h2>Все цифры с пояснениями и источниками</h2>
          </summary>
          {metrics.groups.map((g) => (
            <section className="q-group" key={g.title}>
              <h3>{g.title}</h3>
              <p className="muted" style={{ margin: "0 0 14px", maxWidth: "76ch" }}>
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
        </details>
      )}
    </main>
  );
}

function ChartCard({ chart }: { chart: MetricChart }) {
  const wide = chart.wide || chart.kind === "line" || chart.kind === "dumbbell";
  return (
    <section className={wide ? "card chart-card wide" : "card chart-card"}>
      <div className="card-head" style={{ marginBottom: 4 }}>
        <h2>{chart.title}</h2>
      </div>
      <p className="muted" style={{ margin: "0 0 14px", maxWidth: "90ch" }}>
        {chart.note}
      </p>
      {chart.kind === "line" ? (
        <LineChart chart={chart} />
      ) : chart.kind === "dumbbell" ? (
        <Dumbbell chart={chart} />
      ) : (
        <BarChart chart={chart} />
      )}
      <div className="q-foot">
        <span className="tag mono">{chart.source}</span>
      </div>
    </section>
  );
}

function Legend({ items }: { items: { name: string; className: string }[] }) {
  return (
    <div className="chart-legend">
      {items.map((it) => (
        <span key={it.name}>
          <i className={`sw ${it.className}`} />
          {it.name}
        </span>
      ))}
    </div>
  );
}

/** Горизонтальные столбики от нуля: строка — вариант или набор, столбик — серия. Агент — цветом бренда. */
function BarChart({ chart }: { chart: BarChartData }) {
  return (
    <>
      {chart.series.length > 1 && (
        <Legend
          items={chart.series.map((name, i) => ({ name, className: i === chart.series.length - 1 ? "main" : "" }))}
        />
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
                  title={[chart.series[i], b.text, b.detail].filter(Boolean).join(" · ")}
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
    </>
  );
}

/** Ширина элемента в CSS-пикселях; 0, пока не измерена. */
function useWidth<T extends Element>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

/** Линии по итерациям: ось Y от min до max (для линии ноль не обязателен), точки с подсказками.
 * На широком экране viewBox 900×300 масштабируется под карточку. На узком (меньше 600 px) масштаб
 * уменьшил бы текст до 4–5 px, поэтому viewBox равен ширине в пикселях, подписи оси X короче и в два ряда. */
function LineChart({ chart }: { chart: LineChartData }) {
  const [ref, width] = useWidth<SVGSVGElement>();
  const narrow = width > 0 && width < 600;
  const W = narrow ? Math.round(width) : 900;
  const H = narrow ? 260 : 300;
  const pad = narrow ? { l: 44, r: 24, t: 24, b: 48 } : { l: 56, r: 36, t: 24, b: 36 };
  const inset = narrow ? 14 : 34; // точки не прижаты к оси Y, подписи не налезают на деления
  const xLabel = (label: string, i: number) => {
    if (!/^\d+$/.test(label)) return narrow ? label.split(",")[0] : label; // «итог, dev v5» → «итог»
    return narrow && i > 0 ? label : `итерация ${label}`; // на узком слово «итерация» только у первой
  };
  const xs = (i: number) => pad.l + inset + (i * (W - pad.l - inset - pad.r)) / (chart.x.length - 1);
  const ys = (v: number) => pad.t + ((chart.max - v) * (H - pad.t - pad.b)) / (chart.max - chart.min);
  const ticks: number[] = [];
  for (let v = chart.min; v <= chart.max; v += 5) ticks.push(v);
  return (
    <>
      <Legend
        items={chart.series.map((s) => ({ name: s.name, className: `tone-${s.tone}${s.dashed ? " dashed" : ""}` }))}
      />
      <svg
        ref={ref}
        className={narrow ? "line-chart narrow" : "line-chart"}
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={chart.title}
      >
        {ticks.map((v) => (
          <g key={v}>
            <line className="grid" x1={pad.l} x2={W - pad.r} y1={ys(v)} y2={ys(v)} />
            <text className="axis" x={pad.l - 10} y={ys(v) + 4} textAnchor="end">
              {v} %
            </text>
          </g>
        ))}
        {chart.x.map((label, i) => (
          <text className="axis" key={label} x={xs(i)} y={narrow && i % 2 === 0 ? H - 26 : H - 10} textAnchor="middle">
            {xLabel(label, i)}
          </text>
        ))}
        {chart.series.map((s) => (
          <g key={s.name} className={`tone-${s.tone}`}>
            {s.points.length > 1 && (
              <polyline
                className={s.dashed ? "line dashed" : "line"}
                points={s.points.map((p) => `${xs(p.x)},${ys(p.value)}`).join(" ")}
              />
            )}
            {s.points.map((p) => (
              <circle className="dot" key={p.x} cx={xs(p.x)} cy={ys(p.value)} r={s.points.length > 1 ? 6 : 8}>
                <title>{`${s.name}, ${/^\d+$/.test(chart.x[p.x]) ? `итерация ${chart.x[p.x]}` : chart.x[p.x]}: ${p.text} · ${p.detail}`}</title>
              </circle>
            ))}
          </g>
        ))}
        {chart.series.map((s) => {
          // подписи только на концах линии: первая точка — снизу, последняя — сверху (у пунктира — снизу);
          // на узком экране одиночная точка подписана снизу, иначе подпись наезжает на соседнюю сверху
          const first = s.points[0];
          const last = s.points[s.points.length - 1];
          if (!first) return null;
          const below = s.dashed || (narrow && s.points.length === 1);
          return (
            <g key={`${s.name}-labels`}>
              {s.points.length > 1 && (
                <text className="point-label" x={xs(first.x)} y={ys(first.value) + 24} textAnchor="middle">
                  {first.text}
                </text>
              )}
              <text
                className="point-label"
                x={xs(last.x)}
                y={below ? ys(last.value) + 24 : ys(last.value) - 14}
                textAnchor="middle"
              >
                {last.text}
              </text>
            </g>
          );
        })}
      </svg>
    </>
  );
}

/** Две точки на участника: без агента (серая) и с агентом (синяя); справа — разница в п. п. */
function Dumbbell({ chart }: { chart: DumbbellData }) {
  const pos = (v: number) => `${((v - chart.min) * 100) / (chart.max - chart.min)}%`;
  const ticks: number[] = [];
  for (let v = chart.min; v <= chart.max; v += 10) ticks.push(v);
  return (
    <>
      <Legend
        items={[
          { name: chart.series[0], className: "muted" },
          { name: chart.series[1], className: "main" },
        ]}
      />
      <div className={chart.wideRight ? "db-rows wide-right" : "db-rows"} role="table" aria-label={chart.title}>
        {chart.rows.map((r) => {
          const lo = Math.min(r.a, r.b);
          const hi = Math.max(r.a, r.b);
          const dir = r.b > r.a ? "up" : r.b < r.a ? "down" : "same";
          return (
            <div
              className={r.main ? "db-row main" : "db-row"}
              role="row"
              key={r.label}
              title={`${r.label}: ${r.aText} → ${r.bText} · ${r.detail}`}
            >
              <span className="db-label" role="rowheader">
                {r.label}
              </span>
              <div className="db-track" role="cell">
                <div className={`db-seg ${dir}`} style={{ left: pos(lo), width: `calc(${pos(hi)} - ${pos(lo)})` }} />
                <i className="db-dot a" style={{ left: pos(r.a) }} />
                <i className="db-dot b" style={{ left: pos(r.b) }} />
              </div>
              <span className={chart.wideRight ? "db-delta extra" : `db-delta ${dir}`} role="cell">
                {r.delta}
              </span>
            </div>
          );
        })}
        <div className="db-row axis" aria-hidden="true">
          <span />
          <div className="db-axis">
            {ticks.map((v) => (
              // через одно деление от максимума: на узком экране эти подписи скрыты, чтобы не слипались
              <span key={v} style={{ left: pos(v) }} className={(chart.max - v) % 20 ? "minor" : undefined}>
                {v} %
              </span>
            ))}
          </div>
          <span />
        </div>
      </div>
    </>
  );
}
