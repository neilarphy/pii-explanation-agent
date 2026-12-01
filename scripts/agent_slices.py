"""Точность агента с интервалами, бейзлайны без LLM и срезы — по сохраненным ответам, без LLM.

    uv run python -m scripts.agent_slices            # → docs/reports/metrics/agent.md
    uv run python -m scripts.agent_slices --set v5   # детектор v5 → docs/reports/metrics/agent-v5.md

Основной агент (qwen3.8-27b, харнесс). Одна точность на набор прячет разброс: здесь же она по типам
детектора, ожидаемым вердиктам, видам находок, доменам и длине диалога, у каждой доли — 95 % интервал
Уилсона, у точности набора — еще и кластерный бутстрап по сессиям. Как читать — docs/metrics.md.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from backend.agent.cases import build_cases
from evaluation.agent_metrics import as_filter, macro_f1, misses, per_class, policy_mismatch, usage
from evaluation.baselines import best_threshold, mask_all, model_score, rules
from evaluation.calibration import LOW, by_level, calibrate
from evaluation.coverage import place_only
from evaluation.stats import cluster_bootstrap, interval, wilson
from scripts.evaluate import load_records

OUT = Path("docs/reports/metrics/agent.md")
MIN_SLICE = 20  # худший срез ищем среди срезов не меньше этого


@dataclass(frozen=True)
class Source:
    dataset: str
    answers: str
    prompt: str
    sample: str
    log: str


SOURCES = (
    Source(
        "Свои сценарии",
        "runs/iter7b-scenarios/qwen3.8-27b__harness.jsonl",
        "v2",
        "все находки",
        "runs/detector/scenarios-v1.jsonl",
    ),
    Source(
        "Спорные числа",
        "runs/iter7b-ambiguous/qwen3.8-27b__harness.jsonl",
        "v2",
        "все находки",
        "runs/detector/ambiguous-v1.jsonl",
    ),
    Source(
        "Трудные ПДн (hidden-v1)",
        "runs/iter10-fill/hidden.jsonl",
        "v2",
        "все находки",
        "runs/detector/hidden-v1.jsonl",
    ),
    Source(
        "pii-bench",
        "runs/iter7-domain/qwen3.8-27b__harness.jsonl",
        "v1",
        "до 60 на ожидаемый вердикт",
        "runs/detector/pii-bench.jsonl",
    ),
    Source(
        "pii-bench",
        "runs/iter10-fill/pii-bench.jsonl",
        "v2",
        "остальные находки тех же сессий",
        "runs/detector/pii-bench.jsonl",
    ),
    Source(
        "redmadrobot",
        "runs/iter7-redmadrobot/qwen3.8-27b__harness.jsonl",
        "v1",
        "до 60 на ожидаемый вердикт",
        "runs/detector/redmadrobot.jsonl",
    ),
    Source(
        "redmadrobot",
        "runs/iter10-fill/redmadrobot.jsonl",
        "v2",
        "остальные находки тех же сессий",
        "runs/detector/redmadrobot.jsonl",
    ),
)
# Срезы — на находках без отбора по вердикту: там доли вердиктов как в наборе
SLICED = (
    ("runs/iter10-fill/pii-bench.jsonl", "pii-bench"),
    ("runs/iter10-fill/redmadrobot.jsonl", "redmadrobot"),
)
# Тот же агент (промпт v2) на логах детектора v5: scripts.run_set → runs/v5-dev/
V5 = "runs/v5-dev"
SOURCES_V5 = (
    Source("Свои сценарии", f"{V5}/scenarios-v1.jsonl", "v2", "все находки",
           "runs/detector-v5/scenarios-v1.jsonl"),
    Source("Спорные числа", f"{V5}/ambiguous-v1.jsonl", "v2", "все находки",
           "runs/detector-v5/ambiguous-v1.jsonl"),
    Source("Трудные ПДн (hidden-v1)", f"{V5}/hidden-v1.jsonl", "v2", "все находки",
           "runs/detector-v5/hidden-v1.jsonl"),
    Source("pii-bench", f"{V5}/pii-bench.jsonl", "v2", "до 60 на ожидаемый вердикт",
           "runs/detector-v5/pii-bench.jsonl"),
    Source("redmadrobot", f"{V5}/redmadrobot.jsonl", "v2", "до 60 на ожидаемый вердикт",
           "runs/detector-v5/redmadrobot.jsonl"),
)  # fmt: skip
SLICED_V5 = ((f"{V5}/scenarios-v1.jsonl", "Свои сценарии"), (f"{V5}/hidden-v1.jsonl", "hidden-v1"))
# Финал: замороженный агент один раз на test-v1 (docs/final-protocol.md); путь ответов задает протокол
FINAL = os.environ.get("FINAL_ANSWERS", "runs/final/test-v1.jsonl")
FINAL_LOG = os.environ.get("FINAL_LOG", "runs/detector-v5/test-v1.jsonl")
SOURCES_FINAL = (Source("test-v1", FINAL, "v2", "все находки", FINAL_LOG),)
SETS = {
    "v1": (SOURCES, SLICED, OUT, "детектор v1 (`pii-ru-en-v1`)"),
    "v5": (SOURCES_V5, SLICED_V5, OUT.with_name("agent-v5.md"), "детектор v5 (`pii-ru-en-v5`)"),
    "final": (
        SOURCES_FINAL,
        ((FINAL, "test-v1"),),
        Path("docs/reports/final/agent.md"),
        "детектор v5 (`pii-ru-en-v5`), замороженный агент, test-v1",
    ),
}
# Дозапуск агента на всех находках диалогов без ПДн (раздел «Диалоги без ПДн»), в точность наборов не входит:
# scripts.run_set --logs runs/detector-v5/pii-bench-clean.jsonl --out runs/v5-dev/pii-bench-clean.jsonl
CLEAN_EXTRA = {"v5": (f"{V5}/pii-bench-clean.jsonl",)}
AGREE = ("true_pii", "no_issue")  # детектор прав
KIND = {
    "entity": "детектор принял",
    "rejected": "детектор отклонил",
    "scan": "нашел код",
    "llm": "нашла модель",
}
LENGTH = ((200, "до 200 символов"), (400, "200–400"), (800, "400–800"), (10**9, "больше 800"))
_SESSION = re.compile(r"^(.*)-t\d+-")
# Ошибки, похожие на расхождение разметки набора с политикой проекта, — кандидаты на проверку человеком
DISAGREE = (
    "политика",
    "город без улицы",
    "почта, агент счел ящиком организации",
    "дата без разметки",
)


def disagreement(r: dict) -> str | None:
    """Почему эталон и агент могли разойтись не по вине агента; None — похоже на ошибку агента."""
    says_pii = r["expected"] in ("true_pii", "missed_pii")
    agent_pii = r["got"] in ("true_pii", "missed_pii")
    if policy_mismatch(r):
        return DISAGREE[0]
    if r.get("type") == "ADDRESS" and says_pii and not agent_pii and place_only(r["text"]):
        return DISAGREE[1]
    if r.get("type") == "EMAIL" and says_pii and r["got"] == "false_positive":
        return DISAGREE[2]
    if r.get("type") == "DATE_OF_BIRTH" and not says_pii and agent_pii:
        return DISAGREE[3]  # даты рождения не размечает ни один набор: эталон «не ПДн» по умолчанию
    return None


def session_of(case_id: str) -> str:
    m = _SESSION.match(case_id)
    return m.group(1) if m else case_id


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]


def ok(r: dict) -> bool:
    return r["expected"] == r["got"]


def share(k: int, n: int) -> str:
    if not n:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({interval(lo, hi)})"


def accuracy_by_session(rows: list[dict]) -> tuple[float, float]:
    groups = defaultdict(list)
    for r in rows:
        groups[session_of(r["case_id"])].append(ok(r))

    def stat(sample):
        n = sum(len(g) for g in sample)
        return sum(sum(g) for g in sample) / n if n else 0.0

    return cluster_bootstrap(list(groups.values()), stat)


def confidences(rows: list[dict]) -> list[tuple[float, bool]]:
    """(уверенность, верен ли ответ) для ответов, где агент указал уверенность."""
    return [
        (r["answer"]["confidence"], ok(r))
        for r in rows
        if isinstance(r.get("answer"), dict) and r["answer"].get("confidence") is not None
    ]


CAPS_PER_USD = 700_000  # как в scripts/run_set.py
RUB_PER_MILLION_CAPS = 1500 / 8.5  # пакет bothub Deluxe, как во фронте (labels.ts)


def clean_rows(clean: dict[str, dict[str, list[str]]], answers: dict[str, list[dict]]) -> list[str]:
    by_case = {r["case_id"]: r for rows in answers.values() for r in rows}
    lines = []
    for log, sessions in clean.items():
        if not sessions:
            continue
        flagged = {sid: ids for sid, ids in sessions.items() if ids}
        found = [i for ids in flagged.values() for i in ids]
        full = [ids for ids in flagged.values() if all(i in by_case for i in ids)]
        cleared = sum(all(by_case[i]["got"] == "false_positive" for i in ids) for ids in full)
        lines.append(
            f"| `{log}` | {len(sessions)} | {share(len(flagged), len(sessions))} | {len(found)} "
            f"| {sum(i in by_case for i in found)} | {len(full)} | {share(cleared, len(full))} |"
        )
    return lines


def score_cell(rows: list[dict], baseline: dict) -> str:
    t, k = best_threshold([(*baseline[r["case_id"]]["score"], r["expected"]) for r in rows])
    return f"{share(k, len(rows))}, порог {t:.2f}"


def spend_row(name: str, rows: list[dict]) -> str:
    u = usage(rows)
    if u is None:
        return f"| {name} | {len(rows)} | — | — | — | — |"
    caps = u.cost_usd * CAPS_PER_USD / len(rows)  # cost_usd — сумма по находкам с телеметрией
    return (
        f"| {name} | {len(rows)} | {u.calls:.2f} | {u.seconds_p50:.1f} / {u.seconds_p95:.1f} "
        f"| {caps:,.0f} | {caps * RUB_PER_MILLION_CAPS / 1e6:.2f} |"
    )


def calibration_row(name: str, pairs: list[tuple[float, bool]]) -> str:
    c = calibrate(pairs)
    if not c.n:
        return f"| {name} | 0 | — | — | — | — | — | — | — |"
    auroc = "—" if c.auroc is None else f"{c.auroc:.2f}"
    return (
        f"| {name} | {c.n} | {100 * c.accuracy:.1f} % | {c.mean_confidence:.2f} | {c.ece:.3f} "
        f"| {c.brier:.3f} | {auroc} | {c.wrong_confident} из {c.wrong} | {c.low} / {c.low_wrong} |"
    )


def slice_table(title: str, rows: list[dict], key, order=None) -> tuple[list[str], list]:
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    names = order or sorted(groups, key=lambda g: -len(groups[g]))
    lines = [
        f"**{title}**",
        "",
        "| Срез | Находок | Точность агента (95 %) | Детектор прав |",
        "|---|---|---|---|",
    ]
    found = []
    for name in names:
        items = groups.get(name, [])
        if not items:
            continue
        k = sum(ok(r) for r in items)
        agree = sum(r["expected"] in AGREE for r in items)
        lines.append(
            f"| {name} | {len(items)} | {share(k, len(items))} | {100 * agree / len(items):.0f} % |"
        )
        if len(items) >= MIN_SLICE:
            found.append((k / len(items), name, k, len(items)))
    return [*lines, ""], found


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=sorted(SETS), default="v1", help="версия детектора")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sources, sliced, out, detector = SETS[args.set]
    args.out = args.out or out

    meta: dict[str, dict] = {}  # сессия → длина и домен
    baseline: dict[str, dict[str, str]] = {}  # case_id → вердикт бейзлайна
    clean: dict[
        str, dict[str, list[str]]
    ] = {}  # лог → диалог без ПДн по эталону → принятые находки
    for log in dict.fromkeys(s.log for s in sources):
        clean[log] = {}
        for domain, session, detection, gold in load_records(Path(log)):
            if not gold:
                clean[log][session.id] = [e.id for e in detection.entities]
            meta[session.id] = {
                "chars": sum(len(m.text) for m in session.messages),
                "domain": domain,
            }
            for case in build_cases(detection, session):
                baseline[case.id] = {
                    "mask_all": mask_all(case),
                    "rules": rules(case, session),
                    "score": (
                        case.kind,
                        model_score(case),
                        any(
                            c.source == "regex" and c.decision == "accepted"
                            for c in case.candidates
                        ),
                    ),
                }

    head, filters, mismatch, base, base_filters, calib, spend = [], [], [], [], [], [], []
    confident: list[tuple[float, bool]] = []
    answers: dict[str, list[dict]] = {}
    for s in sources:
        rows = load(s.answers)
        good = [r for r in rows if r["got"] != "ошибка"]
        answers[s.answers] = good
        k = sum(ok(r) for r in good)
        lo, hi = accuracy_by_session(good)
        agree = sum(r["expected"] in AGREE for r in good)
        sessions = len({session_of(r["case_id"]) for r in good})
        head.append(
            f"| {s.dataset} | {s.sample} | {s.prompt} | {len(good)} | {sessions} "
            f"| **{share(k, len(good))}** | {interval(lo, hi)} | {share(agree, len(good))} "
            f"| {macro_f1(per_class(good)):.2f} | {len(rows) - len(good)} |"
        )
        wrong = [r for r in good if not ok(r)]
        why = [disagreement(r) for r in wrong]
        cells = " | ".join(str(why.count(d)) for d in DISAGREE)
        rest = why.count(None)
        mismatch.append(
            f"| {s.dataset}, {s.prompt} | {len(wrong)} | {cells} | {rest} "
            f"| {100 * (len(good) - rest) / len(good):.1f} % |"
        )
        known = [r for r in good if r["case_id"] in baseline]
        if len(known) != len(good):
            raise ValueError(f"{s.answers}: {len(good) - len(known)} находок нет в логе {s.log}")
        by = {
            name: [{**r, "got": baseline[r["case_id"]][name]} for r in good]
            for name in ("mask_all", "rules")
        }
        base.append(
            f"| {s.dataset} | {s.sample} | {s.prompt} | {len(good)} | **{share(k, len(good))}** "
            f"| {share(agree, len(good))} | {share(sum(map(ok, by['mask_all'])), len(good))} "
            f"| {share(sum(map(ok, by['rules'])), len(good))} "
            f"| {macro_f1(per_class(by['rules'])):.2f} | {score_cell(good, baseline)} |"
        )
        rf, rm = as_filter(by["rules"]), misses(by["rules"])
        base_filters.append(
            f"| {s.dataset}, правила кодом | {share(rf.false_removed, rf.false_found)} "
            f"| {share(rf.true_lost, rf.true_found)} | {share(rm.found, rm.missed)} "
            f"| {share(rm.false_alarms, rm.clean)} |"
        )
        spend.append(spend_row(f"{s.dataset}, {s.prompt}", rows))
        pairs = confidences(good)
        confident += pairs
        calib.append(calibration_row(f"{s.dataset}, {s.prompt}", pairs))
        flt, ms = as_filter(good), misses(good)
        filters.append(
            f"| {s.dataset}, {s.prompt} | {share(flt.false_removed, flt.false_found)} "
            f"| {share(flt.true_lost, flt.true_found)} | {share(ms.found, ms.missed)} "
            f"| {share(ms.false_alarms, ms.clean)} | {flt.to_human + ms.to_human} |"
        )

    slices, worst = [], []
    for path, name in sliced:
        rows = answers[path]
        slices += [f"### {name}, промпт v2, {len(rows)} находок", ""]
        tables = [
            ("По типу детектора", lambda r: r.get("type") or "—", None),
            ("По ожидаемому вердикту", lambda r: r["expected"], None),
            ("По виду находки", lambda r: KIND.get(r.get("kind"), r.get("kind")), None),
            (
                "По длине диалога",
                lambda r: next(
                    label
                    for limit, label in LENGTH
                    if meta.get(session_of(r["case_id"]), {}).get("chars", 0) < limit
                ),
                [label for _, label in LENGTH],
            ),
        ]
        if name == "pii-bench":
            tables.append(("По домену", lambda r: r["domain"], None))
        found_all = []
        for title, key, order in tables:
            lines, found = slice_table(title, rows, key, order)
            slices += lines
            found_all += [(acc, f"{title.lower()}: {n}", k, total) for acc, n, k, total in found]
        if found_all:
            _, label, k, total = min(found_all)
            worst.append(f"| {name} | {label} | {share(k, total)} |")
        else:
            worst.append(f"| {name} | срезов от {MIN_SLICE} находок нет | — |")

    text = [
        "# Метрики агента: интервалы, бейзлайн, срезы",
        "",
        f"Основной агент — qwen3.8-27b с харнессом, {detector}. Считается по сохраненным ответам, "
        f"без LLM: `uv run python -m scripts.agent_slices --set {args.set}`. Как читать — "
        "[docs/metrics.md](../../metrics.md).",
        "",
        "## Точность по наборам",
        "",
        "Точность — доля находок, где вердикт агента совпал с эталоном. В скобках 95 % интервал Уилсона "
        "по находкам; рядом — кластерный бутстрап по сессиям (находки одной сессии не независимы, "
        "интервал шире и честнее). «Детектор прав» — бейзлайн без агента: точность, если всегда "
        "отвечать, что детектор не ошибся.",
        "",
        "| Набор | Выборка | Промпт | Находок | Сессий | Точность агента | Бутстрап по сессиям "
        "| Детектор прав (бейзлайн) | macro-F1 | Сбоев |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *head,
        "",
        "Выборка «до 60 на вердикт» завышает долю ошибок детектора, поэтому бейзлайн на ней около 50 %. "
        "«Остальные находки тех же сессий» — без отбора по вердикту, но сессии те же, что в выборке. "
        "Строки v1 и v2 — разные промпты на разных находках: сравнивать их напрямую нельзя.",
        "",
        "## Бейзлайны без LLM",
        "",
        "Агент — объяснятор: вердикт у него идет с объяснением, цитатами и рекомендацией, у бейзлайнов — "
        "только вердикт. Здесь сравнивается точность вердикта на тех же находках "
        "(`evaluation/baselines.py`):",
        "",
        "- *детектор прав* — всегда соглашаться с детектором;",
        "- *маскировать всё* — маскировать все, на что указали детектор или код;",
        "- *детектор + правила кодом* — те же проверки, что агент получает как факты (контрольные "
        "суммы, форматы, «слово вместо значения», реквизиты организации, info@ и 8-800, значение "
        "целиком и склейка по репликам), но решает код;",
        "- *порог по score* — сдвинуть порог модели детектора: принятое моделью ниже порога снять, "
        "отклоненное не ниже порога поднять; находки правил и кода как есть. Порог подобран на тех же "
        "находках (шаг 0,05) — это верхняя граница, на новых данных будет хуже.",
        "",
        "Ни один бейзлайн не говорит «не уверен».",
        "",
        "| Набор | Выборка | Промпт | Находок | Агент (LLM + харнесс) | Детектор прав | Маскировать всё "
        "| Детектор + правила кодом | macro-F1 правил | Порог по score (лучший порог) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *base,
        "",
        "Правила кодом как фильтр (сравнить со строками агента в следующей таблице):",
        "",
        "| Набор | Снял ложных срабатываний | Потерял настоящих ПДн | Нашел пропусков | Ложных тревог |",
        "|---|---|---|---|---|",
        *base_filters,
        "",
        "## Агент после детектора",
        "",
        "| Набор | Снял ложных срабатываний | Потерял настоящих ПДн | Нашел пропусков | Ложных тревог "
        "| На человека |",
        "|---|---|---|---|---|---|",
        *filters,
        "",
        "- *Снял ложных* — из принятых детектором находок, которые по эталону не ПДн, агент сказал «ложное»;",
        "- *Потерял настоящих* — из принятых детектором настоящих ПДн агент сказал «ложное» (самая дорогая ошибка);",
        "- *Нашел пропусков* — из отклоненных детектором или найденных кодом настоящих ПДн агент сказал «пропуск»;",
        "- *Ложных тревог* — из таких же фрагментов без ПДн агент сказал «пропуск».",
        "",
        "## Цена и время на находку",
        "",
        "По телеметрии ответов (`evaluation.agent_metrics.usage`): время — от запроса до ответа "
        "агента, включая повторы; цена — по `usage.cost` провайдера, капсы по курсу "
        f"{CAPS_PER_USD:,} за $ и рубли по пакету bothub ({RUB_PER_MILLION_CAPS:.0f} ₽ за 1 млн). "
        "Находки, закрытые кодом без LLM, входят с нулевой ценой.",
        "",
        "| Набор | Находок | Вызовов LLM на находку | Секунд p50 / p95 | Капсов на находку "
        "| ₽ на находку |",
        "|---|---|---|---|---|---|",
        *spend,
        "",
        "## Диалоги без ПДн: ложные тревоги",
        "",
        "Диалоги, где по разметке набора нет ни одного фрагмента ПДн. *Детектор сработал* — в диалоге "
        "есть хотя бы одна принятая находка; для оператора это ложная тревога. *Агент снял все* — агент "
        "разобрал все такие находки диалога и каждую назвал ложной. Диалоги, где агент разобрал не все "
        "находки (выборка «до 60 на вердикт»), в последние колонки не входят.",
        "",
        "| Лог детектора | Диалогов без ПДн | Детектор сработал | Находок | Разобрал агент "
        "| Диалогов разобрано целиком | Из них агент снял все |",
        "|---|---|---|---|---|---|---|",
        *clean_rows(clean, {**answers, **{p: load(p) for p in CLEAN_EXTRA.get(args.set, ())}}),
        "",
        "## Калибровка уверенности",
        "",
        "Агент пишет в ответе уверенность от 0 до 1 (`evaluation/calibration.py`). *ECE* — средний "
        "разрыв между уверенностью и точностью по 10 корзинам (0 — идеально), *Brier* — средний квадрат "
        "ошибки уверенности, *AUROC* — насколько уверенность отличает верные ответы от неверных "
        "(1 — всегда, 0,5 — как монетка). ECE мал и тогда, когда агент почти всегда прав и почти всегда "
        "пишет 0,95+, поэтому рядом — сколько ошибок он делает уверенно и что ловит порог "
        f"{LOW:.1f}, ниже которого интерфейс помечает ответ «низкая уверенность, проверьте». Ответы без "
        "уверенности (находка закрыта кодом без LLM) не считаются.",
        "",
        "| Набор | Ответов | Точность | Средняя уверенность | ECE | Brier | AUROC "
        f"| Неверных уверенно (≥ {LOW:.1f}) | Ниже {LOW:.1f}: ответов / из них неверных |",
        "|---|---|---|---|---|---|---|---|---|",
        *calib,
        calibration_row("**Все наборы**", confident),
        "",
        "Точность по уровням уверенности, все наборы:",
        "",
        "| Уверенность | Ответов | Верно |",
        "|---|---|---|",
        *(f"| {label} | {n} | {share(k, n)} |" for label, n, k in by_level(confident)),
        "",
        "## Сколько ошибок может быть расхождением разметки",
        "",
        "Эталон агента выведен из разметки набора (`evaluation.metrics.expected`), а наборы размечают "
        "не по нашей политике (`docs/pii-policy.md`): redmadrobot считает ПДн отдельный город и почту "
        "организации, даты рождения не размечает никто. Ниже — ошибки, которые похожи на такое "
        "расхождение. Это кандидаты на проверку человеком, а не засчитанные ответы: последняя колонка — "
        "верхняя граница точности, если все они окажутся расхождением разметки.",
        "",
        "- *политика* — общий ящик организации, 8-800, публичная тестовая карта "
        "(`evaluation.agent_metrics.policy_mismatch`);",
        "- *город без улицы* — адрес без цифр и слов «ул.», «д.», «пр.» и т. п., агент сказал «не ПДн»;",
        "- *почта* — эталон «ПДн», агент сказал «ложное»: в redmadrobot это почти всегда адреса "
        "компаний (ooo-…@mail.ru), но проверено глазами только на redmadrobot;",
        "- *дата без разметки* — агент назвал ПДн дату рождения, а в эталоне ее нет.",
        "",
        "| Набор | Ошибок | Политика | Город без улицы | Почта | Дата без разметки | Остальные "
        "| Верхняя граница точности |",
        "|---|---|---|---|---|---|---|---|",
        *mismatch,
        "",
        "## Худший срез (не меньше 20 находок)",
        "",
        "| Набор | Срез | Точность |",
        "|---|---|---|",
        *worst,
        "",
        "## Срезы",
        "",
        "Только находки без отбора по вердикту (промпт v2). «Детектор прав» — доля находок "
        "среза, где детектор не ошибся: срез, где детектор часто ошибается, труднее и для агента.",
        "",
        *slices,
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(text).rstrip("\n") + "\n", "utf-8", newline="\n")
    print("\n".join([*head, "", *base, "", *worst]))
    print(f"\n→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
