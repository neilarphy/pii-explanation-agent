import { Fragment } from "react";
import type { Citation, Finding, Message } from "../api";
import { KIND, VERDICT, VERDICT_TONE } from "../labels";
import type { Verdict } from "../api";

interface Props {
  messages: Message[];
  findings: Finding[];
  selected: string | null;
  citations: Citation[];
  onSelect: (id: string) => void;
}

interface Piece {
  start: number;
  end: number;
  findings: Finding[];
  cited: boolean;
}

/** Режем реплику по всем границам находок и цитат: каждый кусок знает, кто его покрывает. */
function pieces(text: string, findings: Finding[], citations: Citation[]): Piece[] {
  const cuts = new Set([0, text.length]);
  for (const f of findings) cuts.add(f.start).add(f.end);
  for (const c of citations) cuts.add(c.start).add(c.end);
  const points = [...cuts].filter((p) => p >= 0 && p <= text.length).sort((a, b) => a - b);
  const out: Piece[] = [];
  for (let i = 0; i < points.length - 1; i++) {
    const [start, end] = [points[i], points[i + 1]];
    if (start === end) continue;
    out.push({
      start,
      end,
      findings: findings.filter((f) => f.start <= start && f.end >= end),
      cited: citations.some((c) => c.start <= start && c.end >= end),
    });
  }
  return out;
}

export function Transcript({ messages, findings, selected, citations, onSelect }: Props) {
  return (
    <div className="turns">
      {messages.map((m) => {
        const own = findings.filter((f) => f.turn === m.turn);
        const cites = citations.filter((c) => c.turn === m.turn);
        return (
          <div className="turn" key={m.turn} id={`turn-${m.turn}`} data-dir={m.direction}>
            <div className="who">
              {m.direction === "in" ? "Пользователь" : "Ассистент"}, реплика {m.turn + 1}
            </div>
            <div className="text">
              {pieces(m.text, own, cites).map((p) => {
                const chunk = m.text.slice(p.start, p.end);
                if (p.findings.length === 0) {
                  return p.cited ? (
                    <span className="cite" key={p.start}>
                      {chunk}
                    </span>
                  ) : (
                    <Fragment key={p.start}>{chunk}</Fragment>
                  );
                }
                const top = p.findings.find((f) => f.id === selected) ?? p.findings[0];
                const v = top.result?.verdict;
                return (
                  <span
                    key={p.start}
                    role="button"
                    tabIndex={0}
                    className={`mark${p.cited ? " cite" : ""}`}
                    data-kind={top.kind}
                    data-v={v}
                    data-selected={top.id === selected}
                    title={`${KIND[top.kind]}: ${top.type}${v ? `. ${VERDICT[v].label}` : ""}`}
                    onClick={() => onSelect(top.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelect(top.id);
                      }
                    }}
                  >
                    {chunk}
                  </span>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function Legend() {
  return (
    <div className="legend" aria-label="Обозначения">
      <span>
        <span className="mark" data-kind="entity">
          заливка
        </span>{" "}
        детектор принял
      </span>
      <span>
        <span className="mark" data-kind="rejected">
          пунктир
        </span>{" "}
        детектор отклонил
      </span>
      <span>
        <span className="mark" data-kind="scan">
          волна
        </span>{" "}
        нашел код
      </span>
      <span>
        <span className="cite">маркер</span> цитата агента
      </span>
      <span className="legend-verdicts">
        после разбора:
        {(["false_positive", "missed_pii", "true_pii", "uncertain"] as Verdict[]).map((v) => (
          <span className="tag" data-tone={VERDICT_TONE[v]} key={v}>
            {VERDICT[v].short}
          </span>
        ))}
      </span>
    </div>
  );
}
