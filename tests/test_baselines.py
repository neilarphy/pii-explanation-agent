"""Бейзлайны без LLM: правила кодом и «маскировать всё»."""

from backend.agent.cases import Case
from backend.schemas import Message, Session
from evaluation.baselines import mask_all, rules


def session(*texts):
    return Session(
        id="s",
        messages=[
            Message(turn=i, direction="in" if i % 2 == 0 else "out", text=t)
            for i, t in enumerate(texts)
        ],
    )


def case(kind, type_, text, turn=0, start=None, s=None):
    full = s.messages[turn].text if s else text
    start = full.index(text) if start is None else start
    return Case(
        id=f"s-t{turn}-x1",
        kind=kind,
        turn=turn,
        start=start,
        end=start + len(text),
        text=text,
        type=type_,
        entity_id=None,
        candidates=(),
    )


def test_mask_all():
    assert mask_all(case("entity", "PHONE", "x")) == "true_pii"
    assert mask_all(case("rejected", "PHONE", "x")) == "missed_pii"
    assert mask_all(case("scan", "PHONE", "x")) == "missed_pii"


def test_entity_rules():
    s = session("мой номер телефона ниже")
    assert rules(case("entity", "PHONE", "номер телефона", s=s), s) == "false_positive"
    s = session("пишите на info@company.ru")
    assert rules(case("entity", "EMAIL", "info@company.ru", s=s), s) == "false_positive"
    s = session("почта rus . arzoev @ mail . ru")  # пробелы как в redmadrobot
    assert rules(case("entity", "EMAIL", "rus . arzoev @ mail . ru", s=s), s) == "true_pii"
    s = session("ИНН организации 7707083893")
    assert rules(case("entity", "NATIONAL_ID", "7707083893", s=s), s) == "false_positive"
    s = session("звоните 8 916 204-55-18")
    assert rules(case("entity", "PHONE", "8 916 204-55-18", s=s), s) == "true_pii"
    s = session("карта 1234 5678 9012 3456")  # Луна не сходится
    assert rules(case("entity", "PAYMENT_CARD", "1234 5678 9012 3456", s=s), s) == "false_positive"
    s = session("меня зовут Иван")  # для имен проверки кодом нет — верим детектору
    assert rules(case("entity", "PERSON", "Иван", s=s), s) == "true_pii"


def test_joined_value_beats_fragment_format():
    s = session("Номер начинается с 89164.", "Подскажите оставшиеся цифры.", "Да, дальше 855707.")
    # фрагмент сам по себе не телефон, но склейка по репликам — телефон
    assert rules(case("entity", "PHONE", "89164", s=s), s) == "true_pii"
    assert rules(case("rejected", "PHONE", "855707", turn=2, s=s), s) == "missed_pii"


def test_rejected_and_scan():
    s = session("заказ номер 4815162")  # 7 цифр: код ничего не узнал
    assert rules(case("rejected", "PHONE", "4815162", s=s), s) == "no_issue"
    # 10 цифр подряд — по форме паспорт (4 + 6), как и в фактах агента
    s = session("номер 4815162342")
    assert rules(case("rejected", "PASSPORT", "4815162342", s=s), s) == "missed_pii"
    s = session("ИНН 500100732259")  # ИНН физлица, сумма сходится
    assert rules(case("rejected", "NATIONAL_ID", "500100732259", s=s), s) == "missed_pii"
    s = session("ОГРН 1027700132195")
    assert rules(case("scan", "COMPANY_ID", "1027700132195", s=s), s) == "no_issue"
    s = session("горячая линия 8 800 555-35-35")
    assert rules(case("rejected", "PHONE", "8 800 555-35-35", s=s), s) == "no_issue"


def test_score_threshold_baseline():
    from evaluation.baselines import best_threshold, by_score

    assert by_score("entity", 0.6, False, 0.7) == "false_positive"
    assert by_score("entity", 0.6, True, 0.7) == "true_pii"  # регэксп с валидатором не трогаем
    assert by_score("entity", None, False, 0.7) == "true_pii"
    assert by_score("rejected", 0.45, False, 0.4) == "missed_pii"
    assert by_score("rejected", 0.3, False, 0.4) == "no_issue"
    assert by_score("scan", None, False, 0.4) == "missed_pii"
    rows = [
        ("entity", 0.62, False, "false_positive"),
        ("entity", 0.97, False, "true_pii"),
        ("rejected", 0.45, False, "no_issue"),
    ]
    t, k = best_threshold(rows)
    assert k == 3 and 0.65 <= t <= 0.95
