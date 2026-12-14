"""Reject explicit non-values and non-personal values before merging candidates."""

import re

from .regex_detector import luhn
from .structured import H, ascii_digits

FIELD_END = rf"{H}*(?:[:№=–—-]{H}*)?$"
FIELD_NAMES = frozenset(
    {
        "фио",
        "имя",
        "фамилия",
        "паспорт",
        "снилс",
        "инн",
        "кпп",
        "огрн",
        "огрнип",
        "email",
        "телефон",
        "номер телефона",
        "адрес",
    }
)
MODEL_NON_VALUES = {
    "NATIONAL_ID": FIELD_NAMES,
    "BANK_ACCOUNT": FIELD_NAMES | {"bank_account", "банковский счёт", "расчётный счёт"},
    "PAYMENT_CARD": {
        "банковская карта",
        "банковской карты",
        "карта",
        "карты",
        "карту",
        "номер карты",
        "card_number",
        "card number",
        "cvv",
        "cvc",
    },
    "PASSPORT": {
        "паспорт",
        "паспорта",
        "паспортные данные",
        "свидетельство",
        "свидетельство о рождении",
    },
    "PHONE": {"номер телефона", "телефон", "телефона", "email", "паспорт"},
    "EMAIL": {"email", "e-mail", "почта", "электронная почта", "адрес"},
    "DATE_OF_BIRTH": {
        "свидетельство о рождении",
        "свидетельства о рождении",
        "паспорт",
        "водительское удостоверение",
    },
}
ADDRESS_NON_VALUE = re.compile(
    r"(?:(?:по )?указанному адресу|(?:укажите |уточните )?адрес|"
    r"адрес(?:а|у)? (?:доставки|проживания|регистрации)|город, улицу и дом)"
)
TEST_PANS = {"4111111111111111", "5555555555554444"}
TEST_CARD_PREFIX = re.compile(
    rf"(?i)\b(?:тестов(?:ая|ой|ую){H}+(?:банковск(?:ая|ой|ую){H}+)?карт[аыу]|"
    rf"test{H}+card|sandbox{H}+card|карт[ауы]{H}+из{H}+документации){FIELD_END}"
)
DOCUMENTATION_SUFFIX = re.compile(rf"(?i){H}+из{H}+документации\b")
CARD_PREFIX = re.compile(rf"(?i)\b(?:карт[ау]|card){FIELD_END}")
ORDER_PREFIX = re.compile(
    rf"(?i)\b(?:номер{H}+заказа|заказ(?:а|у)?|трек[- ]?номер|номер{H}+отправления){FIELD_END}"
)
INN_PREFIX = re.compile(rf"(?i)\bинн{FIELD_END}")
KPP_PREFIX = re.compile(rf"(?i)\bкпп{FIELD_END}")
BIRTH_CONTEXT = re.compile(r"(?i)\b(?:дата рождения|родил(?:ся|ась)|dob|born)\b")
HOTLINE_PREFIX = re.compile(
    rf"(?i)\b(?:горяч(?:ая|ую|ей){H}+лини(?:я|ю|и)|служб(?:а|у|ы){H}+поддержки){FIELD_END}"
)
SERVICE_EMAILS = {"info@dostavka.ru", "help@bestbank.ru"}
SERVICE_MAILBOXES = re.compile(r"(?:info|help|support|no-?reply)@[a-z0-9.-]+\.[a-z]{2,}")
SERVICE_MAIL_PREFIX = re.compile(
    rf"(?i)\b(?:(?:нашу{H}+)?служебную{H}+почту|напишите{H}+нам{H}+на){FIELD_END}"
)
OFFICE_PREFIX = re.compile(
    rf"(?i)\b(?:адрес{H}+офиса(?:{H}+компании)?|офис(?:а|е)?(?:{H}+компании)?"
    rf"{H}+(?:на|по{H}+адресу)){FIELD_END}"
)
PERSONAL_ADDRESS = re.compile(
    r"(?i)\b(?:живу|проживаю|зарегистрирован[аы]?|мой\s+адрес|адрес\s+проживания)\b"
)
CLAUSE_BREAK = re.compile(r"[\r\n;!?]|\.(?=\s|$)")


def excluded_candidate(text, candidate) -> bool:
    start, end = candidate.start, candidate.end
    value = text[start:end]
    normalized = " ".join(value.casefold().strip(' \t\r\n:;,?!«»"').split())
    kind = candidate.type
    from_model = candidate.source == "model"
    adjoining_email = text[start - 1 : start] == "@" or text[end : end + 1] == "@"
    if from_model and not adjoining_email:
        if normalized in MODEL_NON_VALUES.get(kind, ()):
            return True
        if kind == "ADDRESS" and ADDRESS_NON_VALUE.fullmatch(normalized):
            return True

    before = text[max(0, start - 120) : start]
    after = text[end : end + 40]
    if kind == "ADDRESS":
        return bool(OFFICE_PREFIX.search(before)) and not PERSONAL_ADDRESS.search(
            CLAUSE_BREAK.split(before)[-1]
        )
    if kind == "EMAIL":
        return normalized in SERVICE_EMAILS or bool(
            SERVICE_MAILBOXES.fullmatch(normalized) and SERVICE_MAIL_PREFIX.search(before)
        )
    if kind not in {"PAYMENT_CARD", "INN", "NATIONAL_ID", "BANK_ACCOUNT", "PHONE", "DATE_OF_BIRTH"}:
        return False
    if not re.fullmatch(r"\+?[0-9\s()–—-]+", value):
        return False
    digits = ascii_digits(value)
    if kind == "PAYMENT_CARD":
        return digits in TEST_PANS and bool(
            TEST_CARD_PREFIX.search(before)
            or (CARD_PREFIX.search(before) and DOCUMENTATION_SUFFIX.match(after))
        )
    if kind in {"INN", "NATIONAL_ID"}:
        return len(digits) == 10 and bool(INN_PREFIX.search(before))
    if kind == "BANK_ACCOUNT" and from_model:
        return (len(digits) == 9 and bool(KPP_PREFIX.search(before))) or (
            13 <= len(digits) <= 19 and bool(ORDER_PREFIX.search(before))
        )
    if kind == "PHONE":
        return (
            len(digits) == 11
            and digits.startswith(("8800", "7800"))
            and bool(HOTLINE_PREFIX.search(before))
        )
    return (
        kind == "DATE_OF_BIRTH"
        and len(digits) == 16
        and luhn(digits)
        and not (
            BIRTH_CONTEXT.search(CLAUSE_BREAK.split(before)[-1])
            or BIRTH_CONTEXT.search(CLAUSE_BREAK.split(after)[0])
        )
    )
