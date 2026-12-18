"""Profile v7: generic format and policy checks on accepted candidates.

Unlike the v6 exclusions, nothing here lists values seen in examples. A check
rejects a candidate only when the value is positively identified as not personal
under the project policy (docs/pii-policy.md): the name of a field instead of its
value, a sum of money, the INN or OGRN of an organisation, a toll-free 8-800
number, a role mailbox, a date that is not a birth date, a city or country
without a street. A value of the wrong type stays masked: a bot token taken for a
card is still a secret.
"""

import re

DIGIT_WORD = re.compile(
    r"(?i)(?<!\w)(?:ноль|нол[ья]|один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|сто|двести|триста|zero|one|two|three|four|five|six|seven|eight|nine)(?!\w)"
)
SERIES = re.compile(r"(?<!\w)[A-ZА-ЯЁ]{1,4}(?!\w)")  # «II-КЗ», «МЮ»: a document series
SERIES_LABEL = re.compile(r"(?i)сери[яиюей]|series")
NUMERIC = frozenset(
    {"PHONE", "PAYMENT_CARD", "BANK_ACCOUNT", "NATIONAL_ID", "PASSPORT", "INN", "SNILS", "OMS"}
)
CURRENCY = re.compile(
    r"(?i)(?:руб|р\.|₽|\$|€|usd|eur|rub|долл|евро|тыс|млн|млрд|коп)",
)
TOLL_FREE = re.compile(r"[78]80[0-9]")  # 8-800..8-809: the called organisation pays
ROLE_MAILBOX = re.compile(
    r"(?:info|help|support|no-?reply|hr|jobs?|careers?|resume|sales|office|admin|contacts?|"
    r"team|press|marketing|service|zakaz|orders?|reception|priem|kadry|buh|"
    r"secretary|feedback|webmaster|postmaster|abuse|billing|partners?|reklama)"
)
INN_LABEL = re.compile(r"(?i)(?<!\w)инн(?!\w)")
HOUSE_AFTER = re.compile(r"[\s,]{0,3}(?:(?:д|дом)\.?\s*)?[0-9]")
BIRTH_CONTEXT = re.compile(
    r"(?i)(?:родил|рожд|д\.\s?р\.?|г\.\s?р\.?|(?<!\w)др(?!\w)|dob|born|birth|возраст)"
)
STREET = re.compile(
    r"(?i)(?<!\w)(?:ул|улиц[аеуы]|просп|пр-т|проспект|пер|переул\w*|бул|бульвар\w*|б-р|ш|шоссе|"
    r"наб|набережн\w*|пл|площад\w*|проезд\w*|тупик\w*|аллея|мкр|микрорайон\w*|д|дом\w*|кв|"
    r"квартир\w*|корп|стр|street|st|avenue|ave|road|rd|apt)(?!\w)"
)


def _digits(value: str) -> str:
    return "".join(ch for ch in value if ch.isascii() and ch.isdigit())


def inn_organisation(digits: str) -> bool:
    weights = (2, 4, 10, 3, 5, 9, 4, 6, 8)
    return len(digits) == 10 and (
        sum(w * int(d) for w, d in zip(weights, digits, strict=False)) % 11 % 10 == int(digits[9])
    )


def ogrn(digits: str) -> bool:
    return (
        len(digits) == 13 and digits[0] in "1235" and int(digits[:12]) % 11 % 10 == int(digits[12])
    )


def money(text: str, start: int, end: int) -> bool:
    """A sum: a currency inside the span or right next to it."""
    before, after = text[max(0, start - 3) : start], text[end : end + 6]
    return bool(
        CURRENCY.search(text[start:end])
        or CURRENCY.match(after.lstrip())
        or re.search(r"[$€₽]\s*$", before)
    )


def policy_check(text: str, candidate) -> tuple[str, str] | None:
    """(check, reason) rejecting an accepted candidate under profile v7, or None."""
    start, end, kind = candidate.start, candidate.end, candidate.type
    value = text[start:end]
    digits = _digits(value)
    from_model = candidate.source == "model"

    if kind in NUMERIC:
        series = SERIES.search(value) and SERIES_LABEL.search(text, max(0, start - 40), end)
        if from_model and not digits and not DIGIT_WORD.search(value) and not series:
            return "no_digits", "invalid_format"  # «номер телефона», «user_id», «ТК РФ»
        if digits and money(text, start, end):
            return "money", "context_mismatch"
        plain = re.fullmatch(r"[0-9\s-]+", value.strip()) is not None
        # a 10-digit passport passes the INN checksum by chance: only an INN by type or by label
        inn_label = kind == "INN" or INN_LABEL.search(text[max(0, start - 30) : start])
        if plain and ((inn_label and inn_organisation(digits)) or ogrn(digits)):
            return "organisation_id", "context_mismatch"
        if kind == "PHONE" and len(digits) == 11 and TOLL_FREE.match(digits):
            return "toll_free", "context_mismatch"
    if kind == "EMAIL" and "@" in value:
        local = value.strip().lower().rpartition("@")[0]
        if ROLE_MAILBOX.fullmatch(local):
            return "role_mailbox", "context_mismatch"
    if kind == "DATE_OF_BIRTH":
        if len(digits) == 10 and value.strip().isdigit():
            return "dob_unix", "invalid_format"  # Unix time
        window = text[max(0, start - 80) : min(len(text), end + 40)]
        if not BIRTH_CONTEXT.search(window):
            return "dob_context", "context_mismatch"
    if (
        kind == "ADDRESS"
        and from_model
        and not digits
        and not STREET.search(value)
        and not HOUSE_AFTER.match(text, end)  # «на Гагарина 105-178»: a street without «ул.»
    ):
        return "address_no_street", "context_mismatch"  # a city, region or country alone
    return None


def policy_reason(text: str, candidate) -> str | None:
    found = policy_check(text, candidate)
    return found[1] if found else None
