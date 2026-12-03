"""Логи детектора v5 (профиль pii-ru-en-v5): новые причины отклонения и типы ИНН / СНИЛС."""

from types import SimpleNamespace

import pytest

from backend.agent.cases import build_cases
from backend.agent.checks import format_check, names_a_type
from backend.agent.detector_adapter import to_detection_log
from backend.schemas import RuleConfig, Session, type_family
from evaluation.metrics import expected, score_detector
from evaluation.pii_bench import GoldSpan
from evaluation.span_eval import VIEWS, evaluate

# ИНН физлица с верной контрольной суммой
INN = "500100732259"
TEXT = f"мой ИНН {INN}, права у меня с собой"
START = TEXT.index(INN)
END = START + len(INN)
RULES = [RuleConfig(id="inn_ru_v1", type="INN", pattern="x", validator="inn_ru")]


def response(entities, candidates):
    """Ответ /v1/detect детектора v5 в той же форме, что у v1."""
    return {
        "entities": entities,
        "trace": {
            "profile": "pii-ru-en-v5",
            "policy_version": "3.0.0",
            "model": {
                "id": "hivetrace/gliner-guard-omni",
                "emit_threshold": 0.2,
                "accept_threshold": 0.5,
                "labels": ["person", "national_id", "driver_license"],
            },
            "candidates": candidates,
        },
    }


def candidate(cid, start, end, type_, source, decision, reason, entity_id=None, **extra):
    return {
        "id": cid,
        "start": start,
        "end": end,
        "type": type_,
        "source": source,
        "decision": decision,
        "reason": reason,
        "entity_id": entity_id,
        **extra,
    }


def v5_log(entities=None):
    session = Session.model_validate(
        {"id": "s1", "messages": [{"turn": 0, "direction": "in", "text": TEXT}]}
    )
    entities = entities or [
        {
            "id": "e1",
            "start": START,
            "end": END,
            "text": INN,
            "type": "INN",
            "candidate_ids": ["c1"],
        }
    ]
    candidates = [
        candidate(
            "c1", START, END, "INN", "regex", "accepted", "rule_passed", "e1", rule_id="inn_ru_v1"
        ),
        # модель тоже нашла номер, но правило точнее
        candidate(
            "c2",
            START,
            END,
            "NATIONAL_ID",
            "model",
            "rejected",
            "superseded_by_specific_rule",
            score=0.71,
            raw_label="national_id",
        ),
        # «права» без номера рядом: контекст не подходит к правилу прав
        candidate(
            "c3",
            TEXT.index("права"),
            TEXT.index("права") + 5,
            "DRIVER_LICENSE",
            "regex",
            "rejected",
            "context_mismatch",
            rule_id="driver_license_ru_v1",
        ),
    ]
    return session, to_detection_log(session, {0: response(entities, candidates)}, RULES)


def test_adapter_accepts_v5_reasons():
    _, log = v5_log()
    assert log.profile == "pii-ru-en-v5"
    reasons = {c.reason for c in log.candidates}
    assert {"context_mismatch", "superseded_by_specific_rule"} <= reasons


def test_inn_finding_is_true_pii_over_national_id_gold():
    session, log = v5_log()
    gold = (GoldSpan(0, START, END, "INN", INN, "pii"),)  # pii-bench: INN → NATIONAL_ID
    assert gold[0].detector_type == "NATIONAL_ID"
    cases = build_cases(log, session)
    inn = next(c for c in cases if c.kind == "entity")
    assert inn.type == "INN"  # исходный тип остается
    assert expected(inn, gold) == ("true_pii", "pii")
    # отклоненные «права» без эталона — не пропуск
    rights = next(c for c in cases if c.kind == "rejected" and c.type == "DRIVER_LICENSE")
    assert expected(rights, gold) == ("no_issue", "none")


def test_detector_metrics_count_inn_as_national_id():
    session, log = v5_log()
    gold = (GoldSpan(0, START, END, "INN", INN, "pii"),)
    legacy = score_detector([(log, gold)])
    assert legacy.by_type["NATIONAL_ID"].tp == 1
    assert legacy.by_type["NATIONAL_ID"].fp == 0 and "INN" not in legacy.by_type
    profile = evaluate([(session, log, gold)], VIEWS[0], {"NATIONAL_ID"})
    assert profile.schemes["strict"].cor == 1 and profile.schemes["strict"].spu == 0


def test_rule_and_model_entities_on_one_value_are_one_case():
    session, log = v5_log(
        entities=[
            {
                "id": "e1",
                "start": START,
                "end": END,
                "text": INN,
                "type": "NATIONAL_ID",
                "candidate_ids": ["c2"],
            },
            {
                "id": "e2",
                "start": START,
                "end": END,
                "text": INN,
                "type": "INN",
                "candidate_ids": ["c1"],
            },
        ]
    )
    entities = [c for c in build_cases(log, session) if c.kind == "entity"]
    assert len(entities) == 1
    assert entities[0].type == "INN"  # при равных границах — более точный тип


@pytest.mark.parametrize(
    ("pii_type", "text", "is_name"),
    [
        ("INN", "мой инн", True),  # «ИНН» заглавными эвристика считает серией, как и раньше
        ("SNILS", "СНИЛС", True),
        ("DRIVER_LICENSE", "водительское удостоверение", True),
        ("OMS", "полис", True),
        ("OMS", "1234567890123456", False),
        ("MILITARY_ID", "АБ 1234567", False),
    ],
)
def test_names_a_type_knows_v5_types(pii_type, text, is_name):
    assert names_a_type(pii_type, text) is is_name


def test_format_check_uses_family():
    assert type_family("INN") == "NATIONAL_ID" and type_family("PERSON") == "PERSON"
    assert format_check("INN", INN) is True
    assert format_check("INN", "500100732250") is False  # контрольная сумма не сходится
    assert format_check("SNILS", "112-233-445 95") is format_check("NATIONAL_ID", "112-233-445 95")
    assert format_check("DRIVER_LICENSE", "77 12 345678") is None  # проверки для прав нет


def test_v1_logs_are_unchanged_by_families():
    """На логах v1 типов INN и SNILS нет: семейство — тождество."""
    for t in ("PERSON", "NATIONAL_ID", "PASSPORT", "PAYMENT_CARD", "ADDRESS"):
        assert type_family(t) == t
    case = SimpleNamespace(kind="entity", turn=0, start=0, end=4)
    assert expected(case, (GoldSpan(0, 0, 4, "NAME", "Анна", "pii"),)) == ("true_pii", "pii")


def test_real_v5_log_runs_through_cases_expected_and_metrics():
    """Настоящий лог детектора v5 (pii-ru-en-v5) на своем сценарии «ИП и организация»."""
    import json
    from pathlib import Path

    from backend.schemas import DetectionLog
    from evaluation.pii_bench import gold_from_json

    raw = json.loads(
        (Path(__file__).parent / "fixtures" / "v5-sc-ip_vs_company-3.json").read_text("utf-8")
    )
    session = Session.model_validate(raw["session"])
    log = DetectionLog.model_validate(raw["log"])
    gold = gold_from_json(raw["gold"])
    assert log.profile == "pii-ru-en-v5"
    assert {"context_mismatch", "superseded_by_specific_rule"} <= {c.reason for c in log.candidates}
    cases = build_cases(log, session)
    verdicts = {c.id: expected(c, gold) for c in cases}
    inn = [c for c in cases if c.kind == "entity" and c.type == "INN"]
    assert inn
    # ИНН предпринимателя — ПДн, ИНН организации — нет: эталон сценария различает их по категории
    assert {c.text: verdicts[c.id][0] for c in inn} == {
        "370046642050": "true_pii",
        "1354903523": "false_positive",
    }
    legacy = score_detector([(log, gold)])
    assert "INN" not in legacy.by_type  # предсказания INN считаются как NATIONAL_ID
