import argparse
import csv
import json
from pathlib import Path

from backend.agent.cases import build_cases
from backend.schemas import DetectionLog, Session
from scripts.review import QUESTIONS, compare, kappa_ci, read_judge, read_sheet


def test_kappa_ci_brackets_point_estimate():
    pairs = [(1, 1)] * 40 + [(0, 0)] * 15 + [(1, 0)] * 3 + [(0, 1)] * 2
    lo, hi = kappa_ci(pairs)
    assert 0 < lo < 0.8 < hi <= 1


def test_sheet_and_judge_join_by_opaque_item(tmp_path):
    key = {"r01": {"source": "gemma", "case_id": "sc-a-1-t0-e1"}}
    (tmp_path / "judge-gemma.jsonl").write_text(
        json.dumps({"case_id": "sc-a-1-t0-e1", **dict.fromkeys(QUESTIONS, 1)}) + "\n", "utf-8"
    )
    sheet = tmp_path / "sheet-taisia.csv"
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["item", *QUESTIONS, "comment"])
        w.writerow(["r01", "1", "да", "n/a", "0", ""])
    human, judge = read_sheet(sheet), read_judge(tmp_path, key)
    assert human["r01"] == {
        "faithful": 1,
        "citations_ok": 1,
        "recommendation_ok": None,
        "verdict_ok": 0,
    }
    rows = compare(human, judge)
    assert len(rows) == 3  # recommendation_ok без пары — не считается
    assert rows[-1].startswith("| verdict_ok | 1 | 0% |")


def test_krippendorff_alpha_and_majority():
    from scripts.review import krippendorff_alpha, majority, together

    assert krippendorff_alpha([[1, 1, 1], [0, 0, 0], [1, 1, None]]) == 1.0
    # один несогласный из трех на двух пунктах из четырех
    alpha = krippendorff_alpha([[1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 1, 0]])
    assert 0 < alpha < 1
    assert krippendorff_alpha([[1, 1], [1, 1]]) is None  # одна категория — альфа не определена
    sheets = {
        "a": {"r1": {"verdict_ok": 1}, "r2": {"verdict_ok": 0}},
        "b": {"r1": {"verdict_ok": 1}, "r2": {"verdict_ok": 1}},
        "c": {"r1": {"verdict_ok": 0}, "r2": {"verdict_ok": None}},
    }
    assert majority(sheets, "r1", "verdict_ok") == 1
    assert majority(sheets, "r2", "verdict_ok") is None  # 1 против 1 — поровну
    judge = {"r1": {"verdict_ok": 1}, "r2": {"verdict_ok": 0}}
    rows = together(sheets, judge)
    assert rows[2].startswith("| verdict_ok |") and "| 1 | 100% |" in rows[2]


# --- выборка второго раунда: страты «вероятно нет» (рубрика v2) ---

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def _cases():
    session = Session.model_validate_json((EXAMPLES / "session.json").read_text("utf-8"))
    log = DetectionLog.model_validate_json((EXAMPLES / "detection_log.json").read_text("utf-8"))
    return {c.id: c for c in build_cases(log, session)}, log


def _row(case, kind: str, correct: bool = True) -> dict:
    """Ответ агента по находке: ok — без признаков риска, cit — одна цитата при ссылке на
    переписку, rec — рекомендация с порогом."""
    quote = {"turn": case.turn, "start": case.start, "end": case.end, "quote": case.text}
    explanation = "Фрагмент — номер заказа, а не карта."
    citations = [quote, {"turn": 0, "start": 0, "end": 5, "quote": "Здрав"}]
    rec = None
    if kind == "cit":
        explanation, citations = "В контексте диалога это номер заказа.", [quote]
    if kind == "rec":
        accepted = next(c for c in case.candidates if c.decision == "accepted")
        rec = {
            "kind": "threshold",
            "target": accepted.rule_id or "hivetrace/gliner-guard-omni",
            "change": "Поднять порог принятия для этого типа выше текущего значения score",
            "rationale": "—",
        }
    got = "false_positive"
    return {
        "case_id": case.id,
        "expected": got if correct else "true_pii",
        "expected_category": "none",
        "got": got,
        "got_category": "none",
        "answer": {
            "entity_id": case.entity_id,
            "verdict": got,
            "category": "none",
            "confidence": 0.9,
            "explanation": explanation,
            "citations": citations,
            "evidence": [],
            "note": "",
            "recommendation": rec,
        },
        "telemetry": {"cost": 0.001},
    }


def test_risk_flags_follow_rubric_v2_points():
    from scripts.review import risk_flags, stratum

    cases, log = _cases()
    card = cases["s-001-t0-e1"]  # приняло правило card_pan_v1
    assert risk_flags(_row(card, "ok"), card, log) == []
    assert risk_flags(_row(card, "cit"), card, log) == ["cit:context"]
    no_quotes = _row(card, "ok")
    no_quotes["answer"]["citations"] = []
    assert risk_flags(no_quotes, card, log) == ["cit:none"]
    wrong_first = _row(card, "ok")
    wrong_first["answer"]["citations"].reverse()
    assert risk_flags(wrong_first, card, log) == ["cit:first"]
    rec = _row(card, "rec", correct=False)
    rec["answer"]["recommendation"]["target"] = "email_ascii_v1"  # правило в находке не участвовало
    rec["answer"]["recommendation"]["change"] = "улучшить распознавание"
    assert risk_flags(rec, card, log) == ["rec:verdict", "rec:target", "rec:vague", "rec:threshold"]
    assert stratum(["cit:context", "rec:threshold"]) == "recommendation"
    assert stratum(["cit:none"]) == "citations" and stratum([]) == "ok"


def test_pick_by_risk_splits_risky_half_between_questions():
    from scripts.review import pick_by_risk

    def run(rec, cit, ok, n=12, share=0.5):
        strata = ["recommendation"] * rec + ["citations"] * cit + ["ok"] * ok
        rows = [{"i": i} for i in range(len(strata))]
        picked = pick_by_risk(rows, strata, n, share)
        got = [strata[r["i"]] for r in picked]
        return got.count("recommendation"), got.count("citations"), got.count("ok")

    assert run(10, 10, 10) == (3, 3, 6)
    assert run(1, 10, 10) == (1, 5, 6)  # рекомендаций мало — добираем цитатами
    assert run(12, 0, 4) == (8, 0, 4)  # «ok» не хватает — добираем рискованными
    assert run(10, 10, 10, share=0.4) == (3, 2, 7)


def _write_sources(tmp_path: Path, sessions: int = 10) -> list[str]:
    """Два источника по `sessions` копий примера сессии: логи детектора и ответы агента."""
    session_text = (EXAMPLES / "session.json").read_text("utf-8")
    log_text = (EXAMPLES / "detection_log.json").read_text("utf-8")
    specs = []
    for name in ("alpha", "beta"):
        logs, answers = [], []
        for i in range(sessions):
            sid = f"{name}-{i:03d}"
            session = Session.model_validate_json(session_text.replace("s-001", sid))
            log = DetectionLog.model_validate_json(log_text.replace("s-001", sid))
            logs.append(
                {"session": session.model_dump(mode="json"), "log": log.model_dump(mode="json")}
            )
            for j, case in enumerate(build_cases(log, session)):
                if case.kind == "entity":
                    answers.append(_row(case, ("ok", "cit", "rec")[(i + j) % 3]))
        for file, rows in ((f"logs-{name}.jsonl", logs), (f"answers-{name}.jsonl", answers)):
            (tmp_path / file).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
            )
        specs.append(
            f"{name}={tmp_path / f'answers-{name}.jsonl'},{tmp_path / f'logs-{name}.jsonl'}"
        )
    return specs


def _export(tmp_path: Path, specs: list[str], out: str, seed: int = 21, exclude=()):
    from scripts.review import export

    args = argparse.Namespace(
        exclude_key=list(exclude),
        source=specs,
        n=12,
        wrong_share=0.5,
        stratify="risk",
        risk_share=0.5,
        seed=seed,
        out_dir=tmp_path / out,
        subsets=tmp_path / "subsets",
    )
    export(args)
    return args.out_dir


def test_stratified_export_is_seeded_balanced_and_blind(tmp_path):
    from scripts.review import _COLUMNS

    specs = _write_sources(tmp_path)
    first, second = _export(tmp_path, specs, "a"), _export(tmp_path, specs, "b")
    other = _export(tmp_path, specs, "c", seed=22)
    # тот же seed — те же байты, другой seed — другой порядок
    assert (first / "sheet.csv").read_bytes() == (second / "sheet.csv").read_bytes()
    assert (first / "key.json").read_bytes() == (second / "key.json").read_bytes()
    assert (first / "key.json").read_bytes() != (other / "key.json").read_bytes()

    key = json.loads((first / "key.json").read_text("utf-8"))
    assert len(key) == 24
    for source in ("alpha", "beta"):  # поровну по источникам, половина — «вероятно нет»
        strata = [k["stratum"] for k in key.values() if k["source"] == source]
        assert len(strata) == 12
        assert (strata.count("recommendation"), strata.count("citations")) == (3, 3)
    ok = [k for k in key.values() if k["stratum"] == "ok"]
    assert all(k["flags"] == [] for k in ok) and len(ok) == 12  # страта следует из признаков

    with (first / "sheet.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == _COLUMNS  # ни источника, ни страты, ни оценок судьи
    text = (first / "sheet.csv").read_text("utf-8-sig")
    for leak in ("alpha", "beta", "stratum", "cit:", "rec:", "case_id"):
        assert leak not in text
    scores = [rows[0].index(q) for q in (*QUESTIONS, "comment")]
    assert all(row[i] == "" for row in rows[1:] for i in scores)  # колонки оценок пустые

    subset = (tmp_path / "subsets" / "a" / "alpha.jsonl").read_text("utf-8").splitlines()
    assert len(subset) == 12 and all("telemetry" not in json.loads(line) for line in subset)


def test_export_takes_per_source_n_and_skips_sessions_of_old_key(tmp_path):
    alpha, beta = _write_sources(tmp_path)
    first = _export(tmp_path, [alpha, beta + ",6"], "a")
    key = json.loads((first / "key.json").read_text("utf-8"))
    assert sum(k["source"] == "beta" for k in key.values()) == 6

    old = tmp_path / "old-key.json"  # прежний набор: в нем сессии alpha-000…alpha-004
    old.write_text(json.dumps({f"r{i}": {"case_id": f"alpha-{i:03d}-t0-e1"} for i in range(5)}))
    second = _export(tmp_path, [alpha], "b", exclude=[old])
    sessions = {
        k["case_id"].rsplit("-t", 1)[0]
        for k in json.loads((second / "key.json").read_text("utf-8")).values()
    }
    assert sessions.isdisjoint({f"alpha-{i:03d}" for i in range(5)})


def test_uncertain_gold_ignores_category():
    from scripts.review import _correct

    row = {"expected": "uncertain", "expected_category": "ambiguous", "got": "uncertain"}
    assert _correct(row | {"got_category": "pii"})
    assert not _correct(row | {"got": "false_positive", "got_category": "none"})


def test_recommendation_agreement_on_rows_with_agreed_verdict():
    from scripts.review import together

    sheets = {  # r1 и r2: вердикт у всех верен; r3: один не согласен с вердиктом
        name: {
            "r1": {"verdict_ok": 1, "recommendation_ok": 1},
            "r2": {"verdict_ok": 1, "recommendation_ok": 0},
            "r3": {"verdict_ok": int(name != "c"), "recommendation_ok": int(name != "c")},
        }
        for name in "abc"
    }
    judge = {
        "r1": {"recommendation_ok": 1},
        "r2": {"recommendation_ok": 0},
        "r3": {"recommendation_ok": 1},
    }
    rows = together(sheets, judge)
    assert rows[-2].startswith("| recommendation_ok | ") and "| 3 | 100% |" in rows[-2]
    assert rows[-1].startswith("| recommendation_ok, все verdict_ok = 1 | 1.00 | 2 | 100% |")
