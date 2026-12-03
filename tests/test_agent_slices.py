"""Какие ошибки агента похожи на расхождение разметки набора с политикой проекта."""

from evaluation.coverage import place_only
from scripts.agent_slices import disagreement, session_of


def row(type_, text, expected, got):
    return {"type": type_, "text": text, "expected": expected, "got": got}


def test_place_only():
    assert place_only("Москва , Россия")
    assert not place_only("ул. Ленина, д. 1")
    assert not place_only("Тверская 7")


def test_disagreement_kinds():
    assert (
        disagreement(row("EMAIL", "info @ firma . ru", "true_pii", "false_positive")) == "политика"
    )
    assert disagreement(row("ADDRESS", "Вольск", "true_pii", "false_positive")) == "город без улицы"
    assert disagreement(row("DATE_OF_BIRTH", "01.01.1990", "false_positive", "true_pii")) == (
        "дата без разметки"
    )
    # адрес с улицей, который агент снял, — ошибка агента
    assert disagreement(row("ADDRESS", "ул. Ленина, д. 1", "true_pii", "false_positive")) is None
    # агент перестраховался на городе — это не расхождение в его пользу
    assert disagreement(row("ADDRESS", "Вольск", "false_positive", "true_pii")) is None


def test_session_of():
    assert session_of("rmr-2437-t0-e2") == "rmr-2437"
    assert session_of("pb-L-DIALOG-17-t3-c1") == "pb-L-DIALOG-17"
