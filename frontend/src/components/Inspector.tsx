import { ArrowClockwise, Sparkle } from "@phosphor-icons/react";
import { useState } from "react";
import { api, ApiError, type Citation, type Finding, type SessionDetail } from "../api";
import { caps, CATEGORY, KIND, KIND_TONE, LOW_CONFIDENCE, REASON, REC_KIND, rub, VERDICT } from "../labels";

const SOURCE: Record<string, string> = {
  live: "Разобрано в сервисе",
  demo: "Из сохраненного прогона",
  fail_open: "Сбой агента: «Объяснить» запустит разбор заново",
};
const SOURCE_TONE: Record<string, string | undefined> = { live: "blue", fail_open: "warn" };

interface Props {
  session: SessionDetail;
  finding: Finding;
  onResult: (f: Finding) => void;
  onCite: (c: Citation) => void;
}

function DetectorFacts({ finding, session }: { finding: Finding; session: SessionDetail }) {
  const accept = session.detector.model.accept_threshold;
  return (
    <dl className="kv">
      <dt>Статус</dt>
      <dd>
        <span className="tag" data-tone={KIND_TONE[finding.kind]}>
          {KIND[finding.kind]}
        </span>
      </dd>
      <dt>Тип</dt>
      <dd className="mono">{finding.type}</dd>
      <dt>Реплика</dt>
      <dd>{finding.turn + 1}</dd>
      {finding.candidates.length === 0 && (
        <>
          <dt>Детектор</dt>
          <dd>кандидатов не выдал</dd>
        </>
      )}
      {finding.candidates.map((c) => (
        <FactRow key={c.id} label={c.source === "model" ? "Модель" : "Правило"}>
          {c.source === "model" ? (
            <>
              <span className="mono">{c.raw_label ?? c.type}</span>, score{" "}
              <span className="mono">{c.score?.toFixed(2) ?? "?"}</span> при пороге{" "}
              <span className="mono">{accept.toFixed(2)}</span>
            </>
          ) : (
            <span className="mono">{c.rule_id}</span>
          )}
          <span className="muted">, {REASON[c.reason] ?? c.reason}</span>
        </FactRow>
      ))}
    </dl>
  );
}

function FactRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </>
  );
}

export function Inspector({ session, finding, onResult, onCite }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const result = finding.result;
  const answer = result?.answer ?? null;
  const failOpen = answer?.evidence.some((e) => e.includes("fail-open")) ?? false;
  // «Не уверен» и сбой уже просят человека; здесь — уверенный по форме ответ с низкой уверенностью
  const lowConfidence =
    answer !== null && !failOpen && result?.verdict !== "uncertain" && answer.confidence < LOW_CONFIDENCE;

  const run = async (force: boolean) => {
    setBusy(true);
    setError(null);
    try {
      onResult(await api.explain(session.id, finding.id, force));
    } catch (e) {
      const err = e as ApiError;
      setError(
        err.status === 429
          ? `${err.message}. Новые разборы откроются через сутки или после смены EXPLAIN_DAILY_LIMIT.`
          : err.message,
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <aside className="inspector" aria-label="Разбор находки">
      <section className="card">
        <div className="card-head" style={{ marginBottom: 12 }}>
          <h2>Находка</h2>
          {result && (
            <span className="verdict-tag end" data-v={result.verdict}>
              {VERDICT[result.verdict].short}
            </span>
          )}
        </div>
        <div className="block" style={{ marginBottom: 14 }}>
          <div className="fragment">{finding.text}</div>
        </div>
        <DetectorFacts finding={finding} session={session} />
      </section>

      <section className="card" aria-live="polite">
        <div className="card-head" style={{ marginBottom: 12 }}>
          <h2>Разбор агента</h2>
          {result && !busy && (
            <button className="btn btn-ghost end" onClick={() => run(true)}>
              <ArrowClockwise size={16} /> Разобрать заново
            </button>
          )}
        </div>

        {!result && !busy && (
          <div>
            <button className="btn btn-primary" onClick={() => run(false)}>
              <Sparkle size={16} weight="fill" /> Объяснить
            </button>
            <p className="muted" style={{ fontSize: 13.5, margin: "10px 0 0" }}>
              Агент прочитает переписку и решение детектора. Обычно от 10 до 40 секунд и около 0,44 ₽ (2 500 капсов).
            </p>
          </div>
        )}

        {busy && (
          <div className="skeleton" aria-label="Агент разбирает находку">
            <i />
            <i />
            <i />
            <i />
          </div>
        )}

        {error && <p className="notice error">{error}</p>}

        {result && !busy && (
          <div style={{ display: "grid", gap: 16 }}>
            <div>
              <p className="verdict-title" data-v={result.verdict}>
                {VERDICT[result.verdict].label}
              </p>
              {answer && <div className="muted">{CATEGORY[answer.category]}</div>}
              {failOpen && (
                <p className="notice" style={{ marginTop: 10 }}>
                  Агент не ответил, поэтому решение детектора не меняется и находка уходит человеку.
                </p>
              )}
              {lowConfidence && (
                <p className="notice" style={{ marginTop: 10 }}>
                  {`Низкая уверенность агента: ${answer.confidence.toLocaleString("ru-RU", { maximumFractionDigits: 2 })}. `}
                  Проверьте решение по переписке: при уверенности ниже{" "}
                  {LOW_CONFIDENCE.toLocaleString("ru-RU")} агент ошибается чаще.
                </p>
              )}
              <p className="explanation">
                {answer
                  ? answer.explanation
                  : "Агент считает, что это не персональные данные, и детектор прав, что не маскирует фрагмент."}
              </p>
            </div>

            {answer && answer.citations.length > 0 && (
              <div>
                <p className="section-title">Опирается на</p>
                <ul className="citations">
                  {answer.citations.map((c, i) => (
                    <li key={i}>
                      <button onClick={() => onCite(c)}>
                        <span className="muted">Реплика {c.turn + 1}: </span>
                        <q className="cite">{c.quote}</q>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {answer?.recommendation && (
              <div>
                <p className="section-title">Что поправить в детекторе</p>
                <div className="block rec">
                  <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                    <span className="tag tag-pill">{REC_KIND[answer.recommendation.kind]}</span>
                    <span className="rec-target">{answer.recommendation.target}</span>
                  </div>
                  <span>{answer.recommendation.change}</span>
                  <span className="muted" style={{ fontSize: 14 }}>
                    {answer.recommendation.rationale}
                  </span>
                </div>
              </div>
            )}

            {answer?.note && (
              <p className="muted" style={{ margin: 0, fontSize: 14 }}>
                {answer.note}
              </p>
            )}

            <div className="meta">
              <span className="tag" data-tone={SOURCE_TONE[result.source]}>
                {SOURCE[result.source]}
              </span>
              {result.model && <span className="tag mono">{result.model}</span>}
              {result.cost_usd > 0 && (
                <span className="tag" title={`${caps(result.cost_usd)} капсов`}>
                  {rub(result.cost_usd)}
                </span>
              )}
              {result.seconds > 0 && <span className="tag">{result.seconds.toFixed(1)} с</span>}
              {result.llm_calls ? <span className="tag">вызовов LLM: {result.llm_calls}</span> : null}
            </div>
          </div>
        )}
      </section>
    </aside>
  );
}
