"""Судья: разбор ответа, сообщение судье, согласие с человеком."""

import json
from pathlib import Path

from backend.agent.cases import build_cases
from backend.schemas import AgentAnswer, DetectionLog, Session
from evaluation.judge import cohen_kappa, judge_messages, parse_verdicts

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_parse_verdicts_handles_na_and_strings():
    v = parse_verdicts(
        {
            "faithful": "1",
            "citations_ok": 0,
            "recommendation_ok": "n/a",
            "verdict_ok": True,
            "unsupported_claims": ["score 0.9"],
            "comment": "ok",
        }
    )
    assert (v.faithful, v.citations_ok, v.recommendation_ok, v.verdict_ok) == (1, 0, None, 1)
    assert v.unsupported_claims == ("score 0.9",)


def test_judge_sees_what_agent_saw_plus_answer():
    session = Session.model_validate_json((EXAMPLES / "session.json").read_text("utf-8"))
    log = DetectionLog.model_validate_json((EXAMPLES / "detection_log.json").read_text("utf-8"))
    answer = AgentAnswer.model_validate(
        json.loads((EXAMPLES / "agent_answers.json").read_text("utf-8"))[0]
    )
    case = build_cases(log, session)[0]
    system, user = judge_messages(case, session, log, answer)
    assert "faithful" in system["content"]
    assert "номер заказа 4276 1234 5678 9014" in user["content"]
    assert '"verdict": "false_positive"' in user["content"]
    assert "Инструкция, по которой работал агент" in user["content"]  # правила агента видны


def test_judge_does_not_see_evidence_added_by_code():
    session = Session.model_validate_json((EXAMPLES / "session.json").read_text("utf-8"))
    log = DetectionLog.model_validate_json((EXAMPLES / "detection_log.json").read_text("utf-8"))
    answer = AgentAnswer.model_validate(
        json.loads((EXAMPLES / "agent_answers.json").read_text("utf-8"))[0]
    )
    answer = answer.model_copy(
        update={"evidence": ["candidate=x-c9", "код подтвердил: телефон", "контекст: заказ"]}
    )
    _, user = judge_messages(build_cases(log, session)[0], session, log, answer)
    assert "candidate=x-c9" not in user["content"] and "код подтвердил" not in user["content"]
    assert "контекст: заказ" in user["content"]


def test_cohen_kappa():
    assert cohen_kappa([(1, 1), (0, 0), (1, 1), (0, 0)]) == 1.0
    assert cohen_kappa([(1, 0), (0, 1), (1, 0), (0, 1)]) == -1.0


def test_rubric_v1_is_default_and_unchanged():
    from evaluation.judge import JUDGE_PROMPT, RUBRICS

    session = Session.model_validate_json((EXAMPLES / "session.json").read_text("utf-8"))
    log = DetectionLog.model_validate_json((EXAMPLES / "detection_log.json").read_text("utf-8"))
    answer = AgentAnswer.model_validate(
        json.loads((EXAMPLES / "agent_answers.json").read_text("utf-8"))[0]
    )
    system, _ = judge_messages(build_cases(log, session)[0], session, log, answer)
    assert system["content"] == JUDGE_PROMPT == RUBRICS["v1"]
    # прежние цифры судьи посчитаны на этом тексте: правка v1 ломает воспроизводимость
    assert "2. citations_ok — цитаты относятся к делу: первая — сама находка" in JUDGE_PROMPT
    assert "не ломает очевидно другие случаи; 0 — если нет." in JUDGE_PROMPT


def test_rubric_v2_replaces_only_citations_and_recommendation():
    from evaluation.judge import (
        CITATIONS_V2,
        JUDGE_PROMPT,
        JUDGE_PROMPT_V2,
        RECOMMENDATION_V2,
    )

    head = JUDGE_PROMPT.split("2. citations_ok")[0]
    tail = JUDGE_PROMPT.split("\nОтдельно — verdict_ok")[1]
    expected = f"{head}{CITATIONS_V2}{RECOMMENDATION_V2}\nОтдельно — verdict_ok{tail}"
    assert expected == JUDGE_PROMPT_V2
    for text in (CITATIONS_V2, RECOMMENDATION_V2):  # по три примера «да» и «нет»
        yes, no = text.split("Примеры «да»:")[1].split("Примеры «нет»:")
        assert yes.count("\n   - ") == 3 and no.count("\n   - ") == 3


def test_rubric_v2_text_is_the_same_for_people():
    from evaluation.judge import CITATIONS_V2, RECOMMENDATION_V2

    doc = (EXAMPLES.parent / "tasks" / "judge-kappa-v2.md").read_text("utf-8")
    assert CITATIONS_V2 in doc and RECOMMENDATION_V2 in doc
