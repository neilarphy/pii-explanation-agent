import pytest

from backend.detectors.app.config import DEFAULT_PROFILE_PATH, load_profile
from backend.detectors.app.errors import ConfigurationError
from backend.detectors.app.observations import ModelObservation, Window
from backend.detectors.app.pipeline import build_response
from backend.detectors.app.regex_detector import RegexDetector
from backend.detectors.app.schemas import Timings
from backend.detectors.tests.helpers import model_run


@pytest.fixture
def v6(profile, monkeypatch):
    monkeypatch.setenv("PROFILE_PATH", str(DEFAULT_PROFILE_PATH.with_name("profile-v6.toml")))
    return load_profile()


def response(profile, text, label=None, span=None, score=0.95):
    candidates = []
    if label is not None:
        start = text.index(span)
        candidates.append(
            ModelObservation(
                label, profile.public_type(label), "w1", 0, start, start + len(span), score
            )
        )
    model = model_run(profile, candidates, windows=(Window("w1", 0, len(text), len(candidates)),))
    return build_response(
        text,
        model,
        RegexDetector(profile).detect(text),
        profile,
        "00000000-0000-0000-0000-000000000001",
        Timings(queue=0, model=0, regex=0, merge=0, total=0),
    )


def test_v6_is_opt_in_and_keeps_model_settings(profile, v6):
    assert profile.name == "pii-ru-en-v5"
    assert not profile.contextual_exclusions
    assert (v6.name, v6.policy_version) == ("pii-ru-en-v6", "3.1.0")
    assert v6.contextual_exclusions
    for name in (
        "emit_threshold",
        "accept_threshold",
        "model_schemas",
        "model_groups",
        "public_types",
    ):
        assert getattr(v6, name) == getattr(profile, name)


def test_contextual_exclusions_requires_toml_boolean(tmp_path):
    configured = tmp_path / "profile.toml"
    configured.write_text(
        f"{DEFAULT_PROFILE_PATH.read_text()}\n".replace(
            "resolve_conflicts = true",
            'resolve_conflicts = true\ncontextual_exclusions = "true"',
            1,
        )
    )
    with pytest.raises(ConfigurationError, match="profile: invalid structure"):
        load_profile(configured)


@pytest.mark.parametrize(
    ("text", "raw_label", "span"),
    [
        ("Укажите адрес доставки.", "address", "адрес доставки"),
        ("Еду по указанному адресу.", "address", "указанному адресу"),
        ("Пришлите ФИО.", "national_id", "ФИО"),
        ("Укажите номер банковской карты.", "card_number", "банковской карты"),
        ("Передаёте карту в параметре card_number без пробелов?", "card_number", "card_number"),
        ("Номер заказа 7607305997599779.", "bank_account", "7607305997599779"),
        ("Статус посылки по заказу 7319366807219130.", "bank_account", "7319366807219130"),
        ("КПП 241501001, ОГРН.", "bank_account", "241501001"),
        ("Пришлите паспорт.", "passport", "паспорт"),
        ("Введите номер телефона.", "phone", "номер телефона"),
        ("2200840515244906", "date_of_birth", "2200840515244906"),
        ("Укажите email.", "email", "email"),
    ],
)
def test_model_exclusions_preserve_trace(profile, v6, text, raw_label, span):
    before = response(profile, text, raw_label, span)
    after = response(v6, text, raw_label, span)
    assert (profile.public_type(raw_label), span) in {(e.type, e.text) for e in before.entities}
    assert (v6.public_type(raw_label), span) not in {(e.type, e.text) for e in after.entities}
    model = next(c for c in after.trace.candidates if c.source == "model")
    assert (model.score, model.decision, model.reason, model.entity_id) == (
        0.95,
        "rejected",
        "context_mismatch",
        None,
    )


def test_contextual_exclusion_preserves_threshold_reason(v6):
    result = response(v6, "Пришлите ФИО.", "national_id", "ФИО", score=0.40)
    (candidate,) = result.trace.candidates
    assert candidate.reason == "below_model_threshold"


@pytest.mark.parametrize(
    ("text", "raw_label", "span", "rule_id"),
    [
        (
            "В песочнице не проходит тестовая карта 4111 1111 1111 1111 из документации.",
            "card_number",
            "4111 1111 1111 1111",
            "card_pan_v1",
        ),
        (
            "Тестовая карта 5555 5555 5555 4444 из документации.",
            "card_number",
            "5555 5555 5555 4444",
            "card_pan_v1",
        ),
        ("Контрагент: ИНН 4704122549.", "national_id", "4704122549", "inn_ru_v1"),
        ("Напишите нам на info@dostavka.ru.", "email", "info@dostavka.ru", "email_ascii_v1"),
        (
            "Напишите на нашу служебную почту help@bestbank.ru.",
            "email",
            "help@bestbank.ru",
            "email_ascii_v1",
        ),
        (
            "Напишите на нашу служебную почту support@megafon.ru.",
            "email",
            "support@megafon.ru",
            "email_ascii_v1",
        ),
        (
            "Сервер недоступен из офиса на ул. Ленина, 5 в городе Самара.",
            "address",
            "ул. Ленина, 5",
            "address_ru_v2",
        ),
        ("Позвоните на горячую линию 8-800-316-52-26.", "phone", "8-800-316-52-26", "phone_ru_v2"),
    ],
)
def test_context_filters_model_and_regex(profile, v6, text, raw_label, span, rule_id):
    before = response(profile, text, raw_label, span)
    after = response(v6, text, raw_label, span)
    assert any(entity.text == span for entity in before.entities)
    assert not after.entities
    rejected = [c for c in after.trace.candidates if c.reason == "context_mismatch"]
    assert {c.source for c in rejected} == {"model", "regex"}
    assert any(c.source == "regex" and c.rule_id == rule_id for c in rejected)


@pytest.mark.parametrize(
    ("text", "raw_label", "span", "kind"),
    [
        ("Моя карта 4111 1111 1111 1111.", "card_number", "4111 1111 1111 1111", "PAYMENT_CARD"),
        (
            "Тестовая карта 4000 0000 0000 0002.",
            "card_number",
            "4000 0000 0000 0002",
            "PAYMENT_CARD",
        ),
        ("Мой ИНН 878015566907.", None, "878015566907", "INN"),
        ("Банковский счёт 7607305997599779.", "bank_account", "7607305997599779", "BANK_ACCOUNT"),
        ("Личная почта support@example.org.", "email", "support@example.org", "EMAIL"),
        ("Напишите нам на ivanov@example.org.", "email", "ivanov@example.org", "EMAIL"),
        ("Мой адрес: ул. Ленина, 5.", "address", "ул. Ленина, 5", "ADDRESS"),
        ("Я живу в офисе на ул. Ленина, 5.", "address", "ул. Ленина, 5", "ADDRESS"),
        (
            "Ранее я звонил на горячую линию. Мой номер 8-800-316-52-26.",
            "phone",
            "8-800-316-52-26",
            "PHONE",
        ),
        (
            "Дата рождения: 12 марта 2023 года.",
            "date_of_birth",
            "12 марта 2023 года",
            "DATE_OF_BIRTH",
        ),
    ],
)
def test_similar_personal_values_still_detected(v6, text, raw_label, span, kind):
    result = response(v6, text, raw_label, span)
    assert (kind, span) in {(e.type, e.text) for e in result.entities}


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("паспорт, серия 99 12", "PASSPORT", "99 12"),
        ("водительское удостоверение серии 77 18", "DRIVER_LICENSE", "77 18"),
        ("военный билет, серия МЗ", "MILITARY_ID", "МЗ"),
        ("военный билет, номер 1920858", "MILITARY_ID", "1920858"),
        ("военный билет АВ№12№34567", "MILITARY_ID", "АВ№12№34567"),
        ("военный билет АВ(12)34567", "MILITARY_ID", "АВ(12)34567"),
        ("свидетельство о рождении, серия II - ОМ", "BIRTH_CERTIFICATE", "II - ОМ"),
        ("свидетельство о рождении II!АВ!123456", "BIRTH_CERTIFICATE", "II!АВ!123456"),
        ("свидетельство о рождении II*АВ*123456", "BIRTH_CERTIFICATE", "II*АВ*123456"),
        ("свидетельство о рождении II+АВ+123456", "BIRTH_CERTIFICATE", "II+АВ+123456"),
        ("СНИЛС: 123 - 456 - 789 01", "SNILS", "123 - 456 - 789 01"),
        ("ОГРНИП 327907006269777", "OGRNIP", "327907006269777"),
        ("CVC 765", "CVC", "765"),
        ("код из SMS 948653", "TOKEN", "948653"),
        (
            "Моя почта: masha точка petrova22 собака gmail точка com.",
            "EMAIL",
            "masha точка petrova22 собака gmail точка com",
        ),
        (
            "Диктую номер: восемь девять два девять девять восемь три один семь пять семь.",
            "PHONE",
            "восемь девять два девять девять восемь три один семь пять семь",
        ),
        (
            "Продиктую номер телефона словами: восемь девять четыре два четыре два пять семь шесть четыре девять.",
            "PHONE",
            "восемь девять четыре два четыре два пять семь шесть четыре девять",
        ),
    ],
)
def test_new_contextual_rules(profile, v6, text, kind, value):
    before = response(profile, text)
    after = response(v6, text)
    assert (kind, value) not in {(e.type, e.text) for e in before.entities}
    start = text.index(value)
    assert (kind, value, start, start + len(value)) in {
        (e.type, e.text, e.start, e.end) for e in after.entities
    }


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("123 - 456 - 789 01", "SNILS"),
        ("ИНН: 327907006269777", "OGRNIP"),
        ("ОГРНИП 327907006269778", "OGRNIP"),
        ("номер заказа 1920858", "MILITARY_ID"),
        ("номер серии 77 18", "DRIVER_LICENSE"),
        ("серия II - ОМ", "BIRTH_CERTIFICATE"),
        ("свидетельство о рождении II!АВ+123456", "BIRTH_CERTIFICATE"),
        ("код 948653", "TOKEN"),
        ("CVV 765 123", "CVC"),
        ("gmail точка com", "EMAIL"),
    ],
)
def test_contextual_rules_reject_ambiguous_values(v6, text, kind):
    assert all(entity.type != kind for entity in response(v6, text).entities)


def test_full_document_is_not_duplicated_with_serial_prefix(v6):
    full = "77 18 № 556677"
    result = response(v6, f"Водительское удостоверение серии {full}")
    assert [(e.type, e.text) for e in result.entities] == [("DRIVER_LICENSE", full)]


@pytest.mark.parametrize(
    ("text", "model_label", "value", "expected"),
    [
        ("ОГРНИП 327907006269777", "bank_account", "327907006269777", "OGRNIP"),
        ("CVC 765", "national_id", "765", "CVC"),
        ("код из SMS 948653", "phone", "948653", "TOKEN"),
        ("водительское удостоверение серии 77 18", "passport", "77 18", "DRIVER_LICENSE"),
    ],
)
def test_contextual_rule_overrides_model_label(v6, text, model_label, value, expected):
    result = response(v6, text, model_label, value)
    assert [(entity.type, entity.text) for entity in result.entities] == [(expected, value)]
    model = next(c for c in result.trace.candidates if c.source == "model")
    assert model.reason == "superseded_by_specific_rule"
