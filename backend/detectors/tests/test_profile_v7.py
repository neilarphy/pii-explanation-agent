from types import SimpleNamespace

import pytest

from backend.detectors.app.config import DEFAULT_PROFILE_PATH, load_profile
from backend.detectors.app.observations import Window
from backend.detectors.app.pipeline import build_response
from backend.detectors.app.policy_filters import inn_organisation, ogrn, policy_check
from backend.detectors.app.regex_detector import RegexDetector
from backend.detectors.app.schemas import Timings
from backend.detectors.tests.helpers import model_run


def load(monkeypatch, name):
    monkeypatch.setenv("PROFILE_PATH", str(DEFAULT_PROFILE_PATH.with_name(name)))
    return load_profile()


def check(text, span, kind, source="model"):
    start = text.index(span)
    candidate = SimpleNamespace(start=start, end=start + len(span), type=kind, source=source)
    found = policy_check(text, candidate)
    return found[0] if found else None


def test_v7_is_opt_in_and_extends_v6(profile, monkeypatch):
    v6 = load(monkeypatch, "profile-v6.toml")
    v7 = load(monkeypatch, "profile-v7.toml")
    assert not profile.policy_filters and not v6.policy_filters
    assert (v7.name, v7.policy_version, v7.policy_filters) == ("pii-ru-en-v7", "3.2.0", True)
    for name in ("emit_threshold", "accept_threshold", "model_schemas", "public_types", "rules"):
        assert getattr(v7, name) == getattr(v6, name)
    assert v7.contextual_exclusions


def test_checksums():
    assert inn_organisation("7707083893")  # ИНН организации
    assert not inn_organisation("7707083894")
    assert ogrn("1027700132195")  # ОГРН организации
    assert not ogrn("1027700132196")


@pytest.mark.parametrize(
    ("text", "span", "kind", "source", "expected"),
    [
        ("Укажите мобильный телефон", "мобильный телефон", "PHONE", "model", "no_digits"),
        ("поле user_id в таблице", "user_id", "NATIONAL_ID", "model", "no_digits"),
        ("по ТК РФ положено", "ТК РФ", "PASSPORT", "model", "no_digits"),
        ("зарплата 276 700 рублей", "276 700", "PAYMENT_CARD", "model", "money"),
        ("доход 365 000,00 рублей", "365 000,00 рублей", "BANK_ACCOUNT", "model", "money"),
        ("ОГРН 1027700132195", "1027700132195", "BANK_ACCOUNT", "model", "organisation_id"),
        ("ИНН 7707083893", "7707083893", "NATIONAL_ID", "model", "organisation_id"),
        ("7707083893", "7707083893", "INN", "regex", "organisation_id"),
        ("звоните 8 800 555-35-35", "8 800 555-35-35", "PHONE", "regex", "toll_free"),
        ("резюме на hr@company.ru", "hr@company.ru", "EMAIL", "regex", "role_mailbox"),
        ("договор от 12.05.2024", "12.05.2024", "DATE_OF_BIRTH", "model", "dob_context"),
        ("ts 1700000000", "1700000000", "DATE_OF_BIRTH", "model", "dob_unix"),
        ("я живу в Москве", "Москве", "ADDRESS", "model", "address_no_street"),
    ],
)
def test_rejects_values_that_are_not_personal(text, span, kind, source, expected):
    assert check(text, span, kind, source) == expected


@pytest.mark.parametrize(
    ("text", "span", "kind", "source"),
    [
        # паспорт из 10 цифр случайно проходит контрольную сумму ИНН — без слова «ИНН» не снимаем
        ("паспорт 7712 987654", "7712 987654", "PASSPORT", "model"),
        ("паспорт 7707083893", "7707083893", "PASSPORT", "model"),
        # токен бота с неверным типом — все равно секрет
        ("token 6996318383:AAEcQfdQhzEg3L", "6996318383:AAEcQfdQhzEg3L", "PAYMENT_CARD", "model"),
        ("свидетельство серия II-КЗ", "II-КЗ", "NATIONAL_ID", "model"),
        ("родился 12.05.1990", "12.05.1990", "DATE_OF_BIRTH", "model"),
        ("Я на Гагарина 105-178, жду", "Гагарина", "ADDRESS", "model"),
        ("живу на ул. Ленина", "ул. Ленина", "ADDRESS", "model"),
        ("пишите anna.petrova@mail.ru", "anna.petrova@mail.ru", "EMAIL", "regex"),
        ("мой +7 916 123-45-67", "+7 916 123-45-67", "PHONE", "regex"),
        ("звонить Анне", "Анне", "PERSON", "model"),
    ],
)
def test_keeps_personal_values(text, span, kind, source):
    assert check(text, span, kind, source) is None


def test_pipeline_rejects_role_mailbox_only_in_v7(monkeypatch):
    text = "Резюме присылайте на hr@company.ru"

    def entities(profile):
        model = model_run(profile, [], windows=(Window("w1", 0, len(text), 0),))
        response = build_response(
            text,
            model,
            RegexDetector(profile).detect(text),
            profile,
            "00000000-0000-0000-0000-000000000001",
            Timings(queue=0, model=0, regex=0, merge=0, total=0),
        )
        return response

    v6 = entities(load(monkeypatch, "profile-v6.toml"))
    v7 = entities(load(monkeypatch, "profile-v7.toml"))
    assert [e.text for e in v6.entities] == ["hr@company.ru"]
    assert v7.entities == []
    email = [c for c in v7.trace.candidates if c.type == "EMAIL"]
    assert [(c.decision, c.reason) for c in email] == [("rejected", "context_mismatch")]
