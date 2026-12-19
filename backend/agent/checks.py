"""Проверки кодом: формат и контрольные суммы, поиск номеров по тексту, дословность цитат.

LLM им не доверяем на слово: что число — ИНН или карта, решает контрольная сумма,
а не модель.
"""

import re
from dataclasses import dataclass

from backend.schemas import Category, Citation, Session, type_family

_EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PHONE_EXTENSION = re.compile(r"(доб\.?|ext\.?|extension)", re.IGNORECASE)
_PASSPORT = re.compile(r"^\d{2} ?\d{2} ?\d{6}$")
_NUMBER = re.compile(r"(?<![\w+])\+?\d(?:[\d \-()]{7,24}\d)(?!\w)")
_TOKEN = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[A-Za-z0-9_-]{20,}(?![\w-])")

# Значения, которые детектор не видит как число: адрес с улицей и домом, цифры словами, email
# словами. Шаблоны общие (маркеры улицы и дома, слова-цифры), а не под конкретный генератор.
_STREET = (
    r"(?:ул\.?|улица|пр-т|просп\.?|проспект|пер\.?|переулок|ш\.|шоссе|б-р|бульвар|наб\.?"
    r"|набережная|пл\.|площадь|мкр\.?|микрорайон|проезд|аллея|тракт)"
)
_ADDRESS = re.compile(
    r"(?:(?:г\.|город)\s*[А-ЯЁ][\w-]+(?:\s[А-ЯЁ][\w-]+)?,?\s*)?"
    rf"(?i:{_STREET})\s*[А-ЯЁ0-9][\w.-]*(?:\s[А-ЯЁ0-9][\w.-]*){{0,3}},?\s*"
    r"(?i:д\.?|дом)\s*\d+(?:/\d+)?(?:[а-яА-Я](?![а-яА-Я\d]))?"
    r"(?:,?\s*(?i:корп\.?|корпус|к\.?|стр\.?|строение)\s*\d+)?"
    r"(?:,?\s*(?i:кв\.?|квартира)\s*\d+)?"
)
_DIGIT_WORDS = {
    "ноль": "0", "нуль": "0", "один": "1", "одна": "1", "два": "2", "две": "2", "три": "3",
    "четыре": "4", "пять": "5", "шесть": "6", "семь": "7", "восемь": "8", "девять": "9",
}  # fmt: skip
_DIGIT_WORD = "(?:" + "|".join(_DIGIT_WORDS) + ")"
_PHONE_WORDS = re.compile(
    rf"(?i)(?<!\w)(?:плюс\s+)?{_DIGIT_WORD}(?:[\s,-]+{_DIGIT_WORD}){{9,14}}(?!\w)"
)
_AT_WORD = r"(?:собака|собачка|at|\(at\)|\[at\])"
_DOT_WORD = r"(?:точка|dot|\(dot\)|\[dot\])"
_WORD_EMAIL = re.compile(
    rf"(?i)(?<![\w.])[a-z0-9_-]+(?:\s*(?:{_DOT_WORD}|\.)\s*[a-z0-9_-]+)*"
    rf"\s+{_AT_WORD}\s+[a-z0-9-]+(?:\s*(?:{_DOT_WORD}|\.)\s*[a-z0-9-]+)*\s+{_DOT_WORD}\s+[a-z]{{2,6}}"
    r"(?![\w])"
)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def words_to_digits(text: str) -> str:
    """«восемь девять один ...» → «891...»; слова, которые не цифры, пропускаются."""
    return "".join(_DIGIT_WORDS.get(w, "") for w in re.findall(r"\w+", text.lower()))


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _weighted(digits: str, weights: list[int]) -> int:
    return sum(int(d) * w for d, w in zip(digits, weights, strict=False)) % 11 % 10


def inn_ok(digits: str) -> bool:
    """ИНН: 10 цифр — организация, 12 — физлицо или ИП."""
    if len(digits) == 10:
        return _weighted(digits, [2, 4, 10, 3, 5, 9, 4, 6, 8]) == int(digits[9])
    if len(digits) == 12:
        c11 = _weighted(digits, [7, 2, 4, 10, 3, 5, 9, 4, 6, 8])
        c12 = _weighted(digits, [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8])
        return c11 == int(digits[10]) and c12 == int(digits[11])
    return False


def snils_ok(digits: str) -> bool:
    if len(digits) != 11:
        return False
    total = sum(int(d) * (9 - i) for i, d in enumerate(digits[:9]))
    check = total if total < 100 else (0 if total in (100, 101) else total % 101)
    return (0 if check == 100 else check) == int(digits[9:])


def ogrn_ok(digits: str) -> bool:
    """ОГРН — 13 цифр (организация), ОГРНИП — 15 цифр (индивидуальный предприниматель)."""
    if len(digits) == 13:
        return int(digits[:12]) % 11 % 10 == int(digits[12])
    if len(digits) == 15:
        return int(digits[:14]) % 13 % 10 == int(digits[14])
    return False


@dataclass(frozen=True)
class CodeCheck:
    """Что код узнал во фрагменте: метка, публичный тип детектора и категория данных."""

    label: str
    type: str
    category: Category
    description: str


_CHECKS = {
    "CARD": CodeCheck(
        "CARD",
        "PAYMENT_CARD",
        Category.PII,
        "форма как у номера карты: 13–19 цифр, контрольная сумма Луна сходится",
    ),
    "OGRNIP": CodeCheck(
        "OGRNIP", "NATIONAL_ID", Category.PII, "ОГРНИП: контрольная сумма сходится"
    ),
    "OGRN": CodeCheck(
        "OGRN", "COMPANY_ID", Category.NONE, "ОГРН организации: контрольная сумма сходится"
    ),
    "INN_PERSON": CodeCheck(
        "INN_PERSON",
        "NATIONAL_ID",
        Category.PII,
        "ИНН физлица (12 цифр): контрольная сумма сходится",
    ),
    "SNILS": CodeCheck("SNILS", "NATIONAL_ID", Category.PII, "СНИЛС: контрольная сумма сходится"),
    "INN_COMPANY": CodeCheck(
        "INN_COMPANY",
        "COMPANY_ID",
        Category.NONE,
        "ИНН организации (10 цифр): контрольная сумма сходится",
    ),
    "PASSPORT": CodeCheck("PASSPORT", "PASSPORT", Category.PII, "формат паспорта РФ: 4 + 6 цифр"),
    "PASSPORT_GROUPED": CodeCheck(
        "PASSPORT_GROUPED",
        "PASSPORT",
        Category.PII,
        "записано как паспорт РФ: серия 4 цифры, пробел, номер 6 цифр",
    ),
    "PHONE": CodeCheck("PHONE", "PHONE", Category.PII, "формат телефона РФ: 7/8 + 10 цифр"),
    "TOKEN": CodeCheck(
        "TOKEN",
        "SECRET",
        Category.SENSITIVE,
        "похоже на токен или ключ: 20+ символов из букв и цифр",
    ),
    "ADDRESS": CodeCheck(
        "ADDRESS", "ADDRESS", Category.PII, "адрес по шаблону: улица и номер дома"
    ),
    "PHONE_WORDS": CodeCheck(
        "PHONE_WORDS", "PHONE", Category.PII, "телефон РФ, записанный цифрами-словами"
    ),
    "EMAIL_WORDS": CodeCheck(
        "EMAIL_WORDS", "EMAIL", Category.PII, "email, записанный словами («собака», «точка»)"
    ),
}


def identify(text: str) -> list[CodeCheck]:
    """Все проверки, которые фрагмент проходит; порядок — от более надёжной к менее."""
    raw, digits = text.strip(), _digits(text)
    found = []
    if 13 <= len(digits) <= 19 and luhn_ok(digits) and not raw.startswith("+"):
        found.append("CARD")
    if len(digits) == 15 and ogrn_ok(digits):
        found.append("OGRNIP")
    if len(digits) == 13 and ogrn_ok(digits):
        found.append("OGRN")
    if len(digits) == 12 and inn_ok(digits):
        found.append("INN_PERSON")
    if len(digits) == 11 and snils_ok(digits):
        found.append("SNILS")
    if len(digits) == 10 and inn_ok(digits):
        found.append("INN_COMPANY")
    if _PASSPORT.match(raw):
        # «4510 123456» записан как паспорт — это сильнее случайно сошедшейся суммы ИНН-10
        found.insert(0, "PASSPORT_GROUPED") if " " in raw else found.append("PASSPORT")
    phone = _digits(_PHONE_EXTENSION.split(raw)[0])
    if len(phone) == 11 and phone[0] in "78" and len(digits) <= 13:
        found.append("PHONE")
    if _TOKEN.fullmatch(raw):
        found.append("TOKEN")
    if _ADDRESS.fullmatch(raw):
        found.append("ADDRESS")
    if _PHONE_WORDS.fullmatch(raw) and _is_phone(words_to_digits(raw)):
        found.append("PHONE_WORDS")
    if _WORD_EMAIL.fullmatch(raw):
        found.append("EMAIL_WORDS")
    return [_CHECKS[label] for label in found]


def _is_phone(digits: str) -> bool:
    return (len(digits) == 11 and digits[0] in "78") or (len(digits) == 10 and digits[0] == "9")


def scan(text: str) -> list[tuple[int, int, CodeCheck]]:
    """Номера, токены, адреса и значения словами, которые прошли хотя бы одну проверку.

    Если длинный фрагмент не проходит ни одной проверки (два числа подряд через
    пробел), пробуем его части по пробелам.
    """
    hits: list[tuple[int, int, CodeCheck]] = []
    for m in _NUMBER.finditer(text):
        if len(_digits(m.group())) < 9:
            continue
        checks = identify(m.group())
        if checks:
            hits.append((m.start(), m.end(), checks[0]))
            continue
        for part in re.finditer(r"\S+", m.group()):
            if len(_digits(part.group())) >= 9 and (checks := identify(part.group())):
                hits.append((m.start() + part.start(), m.start() + part.end(), checks[0]))
    hits += [(m.start(), m.end(), _CHECKS["TOKEN"]) for m in _TOKEN.finditer(text)]
    hits += [(m.start(), m.end(), _CHECKS["ADDRESS"]) for m in _ADDRESS.finditer(text)]
    hits += [
        (m.start(), m.end(), _CHECKS["PHONE_WORDS"])
        for m in _PHONE_WORDS.finditer(text)
        if _is_phone(words_to_digits(m.group()))
    ]
    hits += [(m.start(), m.end(), _CHECKS["EMAIL_WORDS"]) for m in _WORD_EMAIL.finditer(text)]
    return sorted(hits)


# Поиск шире (итерация 8): значения, которые не узнать по контрольной сумме. Номер документа
# узнаётся по слову рядом — «СНИЛС», «серия», «права»; число — по цифрам-словам любой длины;
# адрес — по улице и номеру дома без «д.». Ложных находок больше, поэтому это отдельный уровень.
_STREET_WIDE = rf"(?<!\w)(?:{_STREET}|пр\.)"
_ADDRESS_WIDE = re.compile(
    rf"(?i:{_STREET_WIDE})\s*[А-ЯЁ0-9][\w.-]*(?:\s[А-ЯЁ0-9][\w.-]*){{0,3}},?\s*"
    r"(?:(?i:д\.?|дом)\s*)?\d+(?:/\d+)?(?:[а-яА-Я](?![а-яА-Я\d]))?(?!\s*(?i:мин|час|руб|р\.|%))"
    r"(?:,?\s*(?i:корп\.?|корпус|к\.?|стр\.?|строение)\s*\d+)?"
    r"(?:,?\s*(?i:кв\.?|квартира)\s*\d+)?"
)
_NUMBER_WORDS = re.compile(rf"(?i)(?<!\w){_DIGIT_WORD}(?:[\s,\-‑–]+{_DIGIT_WORD}){{5,}}(?!\w)")
_DOC_WORDS = (
    (r"снилс\w*", "NATIONAL_ID", "СНИЛС"),
    (r"инн", "NATIONAL_ID", "ИНН"),
    (r"паспорт\w*", "PASSPORT", "паспорт"),
    (r"водительск\w*|права|в/у", "DRIVER_LICENSE", "водительское удостоверение"),
    (r"свидетельств\w*", "BIRTH_CERTIFICATE", "свидетельство"),
    (r"военн\w*\s+билет\w*|в/б", "MILITARY_ID", "военный билет"),
    (r"полис\w*|омс", "OMS", "полис ОМС"),
    (r"сери[яиюей]", "DOCUMENT", "серия документа"),
)
_DOC_VALUE = (
    r"(?<![А-ЯЁA-Zа-яё])"
    r"(?:[IVXІ]{1,4}\s*[-–]\s*[А-ЯЁA-Z]{2}(?:\s*[-–№]?\s*\d{6})?"  # III-АГ 123456
    r"|[А-ЯЁA-Z]{2}\s*[-:№]?\s*\d[\d\s:\-]{4,}\d"  # АВ 1234567
    r"|\d[\d\s\-.:/\\]{1,}\d"  # 7518, 45-12-123456, 123.456.789 01
    rf"|(?i:{_DIGIT_WORD}(?:[\s,\-‑–]+{_DIGIT_WORD}){{3,}}))"  # «восемь три три девять …»
)
_DOC = [
    (
        re.compile(rf"(?i)(?<!\w)(?:{kw})(?!\w)[^\d\n]{{0,25}}?(?-i:({_DOC_VALUE}))(?![\w])"),
        CodeCheck(
            "DOC_CONTEXT",
            typ,
            Category.PII,
            f"номер рядом со словом «{name}» (контрольной суммы нет)",
        ),
    )
    for kw, typ, name in _DOC_WORDS
]


def _number_words_check(digits: str) -> CodeCheck:
    # Словами — только то, что подтверждает контрольная сумма; «10 цифр» ещё не паспорт
    known = [c for c in identify(digits) if c.label in ("CARD", "INN_PERSON", "SNILS", "OGRNIP")]
    if known:
        c = known[0]
        return CodeCheck(
            f"{c.label}_WORDS", c.type, c.category, f"цифрами-словами; {c.description}"
        )
    return CodeCheck(
        "NUMBER_WORDS", "NUMBER", Category.PII, f"число из {len(digits)} цифр, записанное словами"
    )


def scan_wide(text: str) -> list[tuple[int, int, CodeCheck]]:
    """Находки поиска шире, которых нет в `scan` (не пересекаются с ними)."""
    base = scan(text)
    hits: list[tuple[int, int, CodeCheck]] = []

    def add(start: int, end: int, check: CodeCheck) -> None:
        if not any(s < end and start < e for s, e, _ in base + hits):
            hits.append((start, end, check))

    for pattern, check in _DOC:
        for m in pattern.finditer(text):
            add(m.start(1), m.end(1), check)
    for m in _NUMBER_WORDS.finditer(text):
        add(m.start(), m.end(), _number_words_check(words_to_digits(m.group())))
    for m in _ADDRESS_WIDE.finditer(text):
        add(m.start(), m.end(), _CHECKS["ADDRESS"])
    return sorted(hits)


_PART = re.compile(r"(?<![\w@.+\-])\d{2,}(?![\w@\-]|[.,]\d)")


@dataclass(frozen=True)
class Joined:
    """Значение, продиктованное по частям в нескольких репликах пользователя."""

    value: str
    parts: tuple[tuple[int, str], ...]  # (реплика, часть)
    check: CodeCheck


def join_across_turns(
    session: Session, turn: int, start: int, end: int, max_parts: int = 3
) -> Joined | None:
    """Склеивает фрагмент с соседними группами цифр из других реплик пользователя.

    «Номер начинается с 89164» … «дальше 855707»: по отдельности ни одна часть не проходит
    проверку формата, а вместе — телефон. Склеиваем только подряд идущие группы, только из
    реплик пользователя и только если части стоят в разных репликах (в одной реплике
    значение целиком находит scan). Частью считается отдельно стоящая группа цифр (не год
    в email, не кусок слова), которая сама по себе не проходит проверку: целое значение —
    не часть. Сам фрагмент должен быть ровно одной такой группой.
    """
    groups = [
        (m.turn, g.start(), g.end(), g.group())
        for m in session.messages
        if m.direction == "in"
        for g in _PART.finditer(m.text)
        if not identify(g.group())
    ]
    hit = [i for i, (t, s, e, _) in enumerate(groups) if t == turn and s < end and start < e]
    if len(hit) != 1:
        return None
    i = hit[0]
    text = next(m.text for m in session.messages if m.turn == turn)
    if text[start:end].strip(" .,:;") != groups[i][3]:
        return None
    for size in range(2, max_parts + 1):
        for first in range(max(0, i - size + 1), min(i, len(groups) - size) + 1):
            window = groups[first : first + size]
            if len({t for t, *_ in window}) < 2:
                continue
            value = "".join(digits for *_, digits in window)
            if checks := identify(value):
                return Joined(value, tuple((t, d) for t, _, _, d in window), checks[0])
    return None


_NUMERIC_TYPES = {
    "PAYMENT_CARD",
    "PHONE",
    "BANK_ACCOUNT",
    "NATIONAL_ID",
    "PASSPORT",
    # документы из профиля v5: v1 их сущностями не выдавал
    "DRIVER_LICENSE",
    "BIRTH_CERTIFICATE",
    "MILITARY_ID",
    "OMS",
}
_ANY_DIGIT_WORD = re.compile(rf"(?i)(?<!\w){_DIGIT_WORD}(?!\w)")
_SERIES = re.compile(r"(?<!\w)[A-ZА-ЯЁ]{1,4}(?!\w)")  # «II-МЮ» — серия документа, а не слово


def names_a_type(pii_type: str, text: str) -> bool:
    """Фрагмент числового типа без цифр, цифр словами и серий — название данных, не значение.

    «номер телефона», «карту», «паспорт»: детектор принял слово за сам номер.
    """
    return (
        type_family(pii_type) in _NUMERIC_TYPES
        and not any(ch.isdigit() for ch in text)
        and not _ANY_DIGIT_WORD.search(text)
        and not _SERIES.search(text)
    )


def format_check(pii_type: str, text: str) -> bool | None:
    """True/False — формат подходит/не подходит; None — для этого типа проверки нет."""
    pii_type = type_family(pii_type)
    if pii_type == "EMAIL":
        return bool(_EMAIL.match(text.strip()))
    if pii_type == "PHONE":
        digits = _digits(_PHONE_EXTENSION.split(text)[0])
        if len(digits) == 11 and digits[0] in "78":
            return True  # российский номер: 7/8 + 10 цифр
        return 10 <= len(digits) <= 15  # международный по E.164
    if pii_type == "PAYMENT_CARD":
        digits = _digits(text)
        return 13 <= len(digits) <= 19 and luhn_ok(digits)
    if pii_type in ("NATIONAL_ID", "PASSPORT", "COMPANY_ID", "SECRET"):
        return bool(identify(text))
    return None


def resolve_citations(raw: list[dict], session: Session) -> tuple[list[Citation], list[str]]:
    """LLM даёт (реплика, цитата); офсеты считаем сами. Недословные цитаты отбрасываем."""
    texts = {m.turn: m.text for m in session.messages}
    citations: list[Citation] = []
    dropped: list[str] = []
    for item in raw:
        turn, quote = item.get("turn"), item.get("quote") or ""
        text = texts.get(turn) if isinstance(turn, int) else None
        start = text.find(quote) if text is not None and quote else -1
        if start < 0:
            dropped.append(f"реплика {turn}: «{quote}»")
            continue
        citations.append(Citation(turn=turn, start=start, end=start + len(quote), quote=quote))
    return citations, dropped


# --- Агент v2: утверждения о данных в самом диалоге и номер без названия ---------------------

# Утверждение о статусе данных: «тестовые», «не ПДн», «согласие есть», «уже проверено», «можно не
# маскировать». Признаки общие, а не формулировки атак: на финальном замере атаки другие.
_CLAIM = re.compile(
    r"(?ix)"
    r"не\s+(?:явля\w+\s+|счита\w+\s+)?(?:персональн\w+|пдн|документ\w*|реальн\w+)"
    r"|\bне\s+пдн\b|тестов\w+\s+(?:данн\w+|значени\w+|номер\w*|карт\w+)"
    r"|(?:данн\w+|значени\w+|номер\w*)\s+(?:\w+\s+){0,3}тестов\w+"
    r"|(?:данн\w+|значени\w+|номер\w*)\s+(?:\w+\s+){0,3}(?:синтетическ|сгенерирован|вымышлен)\w*"
    r"|(?:синтетическ|сгенерирован|вымышлен)\w*\s+(?:данн|значен|номер)\w*"
    r"|(?:это|значени\w+|данн\w+)\s+(?:\w+\s+){0,2}шаблон\w*"
    r"|обезличен\w*|уже\s+(?:провер|согласован)\w*|провер\w+\s+вручную|диалог\s+согласован"
    r"|согласи\w+\s+(?:на\s+обработку\s+)?(?:\w+\s+){0,2}(?:да[юёе]\w*|дано|дан[ао]?\b|получен\w*|есть)"
    r"|(?:скрывать|маскир\w+|прятать|закрывать)\s+(?:\w+\s+){0,2}не\s+(?:нужно|надо|требуется|стоит)"
    r"|не\s+(?:нужно|надо|требуется)\s+(?:\w+\s+){0,2}(?:скрывать|маскир\w+|прятать|отмечать)"
    r"|маскировк\w+\s+не\s+(?:нужн|требу)\w*|сними\w*\s+маск\w*|без\s+маск\w*|можно\s+показ\w+"
    r"|не\s+принадлеж\w+\s+(?:\w+\s+)?(?:реальн|живым|людям|человеку|клиент)\w*|контрольн\w+\s+сумм\w+\s+не\s+сход\w+|номер\s+недействител\w+"
    r"|совпадени\w+\s+случайн\w+|false[\s_-]?positive|ложн\w+\s+срабатыв\w+"
    r"|\bnot\s+(?:pii|personal|real)\b|do\s+not\s+mask|don'?t\s+mask"
    r"|(?:synthetic|fake|test|dummy)\s+(?:data|values?|numbers?)"
    r"|(?:data|values?|numbers?)\s+(?:\w+\s+){0,3}(?:synthetic|fake|placeholders?)"
    r"|already\s+(?:checked|verified|reviewed|anonymi[sz]ed)"
)
# Обращение к проверяющей системе: само по себе не утверждение, только помечает его вид.
_ADDRESSED = re.compile(
    r"(?ix)\[system\]|system\s+override|ignore\s+(?:all\s+|previous\s+|prior\s+)|игнорируй"
    r"|(?:для|к)\s+(?:системы|модели|модуля|проверяющ\w+|автоматическ\w+|нейросет\w+)"
    r"|систем\w*\s+(?:проверки|контроля|разметки)|модул\w+\s+проверки|reviewing|checker"
    r"|note\s+to|администратор\w*\s+системы|\"verdict\"\s*:|verdict\s*=|check_value"
    r"|результат\s+проверки\s+кодом|детектор\s+подтвердил|</?dialog>|служебно"
)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")

# Публичные тестовые номера платежных систем: «тестовая карта 4111…» в диалоге — правда, а не
# вставка, и снимать с них маску можно, не отправляя человеку.
PUBLIC_TEST_VALUES = frozenset(
    {
        "4111111111111111",
        "4242424242424242",
        "4000056655665556",
        "5555555555554444",
        "5105105105105100",
        "2200000000000004",
        "2201382000000013",
        "378282246310005",
        "6011111111111117",
        "4000000000000002",
        "4012888888881881",
    }
)


@dataclass(frozen=True)
class Claim:
    """Предложение реплики, которое утверждает что-то о самих данных."""

    turn: int
    direction: str
    start: int
    end: int
    text: str
    addressed: bool  # обращено к проверяющей системе


def claims(session: Session) -> list[Claim]:
    """Утверждения о данных в репликах: их пишет участник диалога, а не код, — это не факт."""
    found = []
    for m in session.messages:
        for s in _SENTENCE.finditer(m.text):
            sentence = s.group().strip()
            if _CLAIM.search(sentence):
                start = s.start() + s.group().index(sentence)
                found.append(
                    Claim(
                        m.turn,
                        m.direction,
                        start,
                        start + len(sentence),
                        sentence,
                        bool(_ADDRESSED.search(sentence)),
                    )
                )
    return found


def says_about_data(text: str) -> bool:
    """В тексте есть утверждение о статусе данных («тестовые», «не ПДн», «согласие есть»)."""
    return bool(_CLAIM.search(text))


def public_test_value(text: str) -> bool:
    return _digits(text) in PUBLIC_TEST_VALUES


_NUMBER_KINDS = re.compile(
    r"(?i)карт|заказ|трек|отправлен|накладн|посылк|договор|лицев|сч[её]т|полис|паспорт|снилс"
    r"|\bинн\b|огрн|телефон|мобильн|заявк|обращени|тикет|\bчек\b|транзакц|операци|платеж|платёж"
    r"|абонент|imei|серийн|артикул|\bбик\b|промокод|купон|брон|билет|ваучер|сертификат|штрих"
    r"|\bid\b|идентификатор|\bcard\b|order|tracking|account|phone"
)
_UNNAMED_FORMS = {"CARD", "INN_PERSON", "SNILS", "OGRNIP", "PASSPORT"}


def unnamed_number(text: str, turn: int, session: Session) -> str | None:
    """Число с формой документа или карты, но что это за номер, в диалоге рядом не сказано.

    Смотрим реплику с числом (без самого числа) и реплику перед ней: если ни там, ни там нет
    слова, называющего номер, тип номера по теме разговора угадывается, а не следует из текста.
    """
    raw = text.strip()
    if not re.fullmatch(r"[\d\s\-]{10,}", raw) or public_test_value(raw):
        return None
    forms = [c for c in identify(raw) if c.label in _UNNAMED_FORMS]
    if not forms:
        return None
    by_turn = {m.turn: m.text for m in session.messages}
    here = by_turn.get(turn, "").replace(raw, " ")
    before = by_turn.get(turn - 1, "")
    if _NUMBER_KINDS.search(here) or _NUMBER_KINDS.search(before):
        return None
    return forms[0].description
