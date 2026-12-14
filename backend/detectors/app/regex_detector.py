"""CPU-only standard-library regex adapter; safe to import without CUDA or Pydantic."""

import re

from .config import MAX_CANDIDATES, Profile
from .errors import ConfigurationError, TraceLimitError
from .observations import RegexMetadata, RegexObservation, RegexRun, RuleCount
from .phone_words import valid_phone_words
from .structured import (
    STRUCTURED_VALIDATORS,
    labelled_snils,
    non_payment_context,
    passport_context,
    structured_reason,
    valid_phone_ru,
)


def word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def valid_boundary(text: str, start: int, end: int, validator: str) -> bool:
    left = text[start - 1] if start else ""
    right = text[end] if end < len(text) else ""
    if validator in {"email_ascii", "email_words_ru"}:
        if left and (left.isalnum() or left in "._%+@-"):
            return False
        if right and (right.isalnum() or right in "_%+@-"):
            return False
        if right == "." and end + 1 < len(text):
            after = text[end + 1]
            if after.isalnum() or after in "-.":
                return False
        return True
    if (left and word_char(left)) or (right and word_char(right)):
        return False
    if validator == "phone_words_ru":
        # Do not accept a spoken prefix of a mixed words-and-digits number.
        after = end
        while after < len(text) and (text[after].isspace() or text[after] in ",–—-"):
            after += 1
        if after < len(text) and text[after].isdigit():
            return False
    if validator == "ip_address" and (
        left == "." or (right == "." and end + 1 < len(text) and text[end + 1] in ".0123456789")
    ):
        return False
    if validator in {
        "card_pan",
        "phone_ru_v2",
        "phone_context",
        "inn",
        "ogrnip",
        "snils",
        "snils_context_ru",
        "oms_policy",
        "passport_ru",
        "passport_context_ru",
        "driver_license_ru",
        "birth_certificate",
        "military_id",
        "document_numeric_series",
        "military_series_or_number",
        "military_separated",
        "birth_series",
        "birth_separated",
        "cvc",
        "sms_code",
    }:
        # A greedy 19-digit match must not pass as a prefix of a longer PAN,
        # including the same ASCII separators permitted by the rule.
        before = start - 1
        after = end
        separators = "-–—." if validator == "oms_policy" else "-–—"
        while before >= 0 and (text[before].isspace() or text[before] in separators):
            before -= 1
        while after < len(text) and (text[after].isspace() or text[after] in separators):
            after += 1
        if (before >= 0 and text[before].isdigit()) or (
            after < len(text) and text[after].isdigit()
        ):
            return False
    return True


def valid_email(value: str) -> bool:
    local, domain = value.split("@")
    parts = domain.split(".")
    return (
        value.isascii()
        and len(local) <= 64
        and len(value) <= 254
        and all(
            1 <= len(part) <= 63 and not part.startswith("-") and not part.endswith("-")
            for part in parts
        )
        and re.fullmatch("[A-Za-z]{2,63}", parts[-1]) is not None
    )


def luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def validate(text: str, start: int, end: int, validator: str, resolve_conflicts=False) -> str:
    if not valid_boundary(text, start, end, validator):
        return "invalid_boundary"
    value = text[start:end]
    if validator == "passport_context_ru" and not passport_context(text, start, end):
        return "context_mismatch"
    if validator == "snils_context_ru":
        reason = structured_reason(value, "snils")
        if reason == "checksum_failed" and labelled_snils(text, start, end):
            return "rule_passed"
        return reason
    if validator in STRUCTURED_VALIDATORS:
        return structured_reason(value, validator)
    if validator == "phone_ru_v2":
        return "rule_passed" if valid_phone_ru(value) else "invalid_format"
    if validator == "card_pan" and resolve_conflicts and non_payment_context(text, start):
        return "context_mismatch"
    digits = value.replace(" ", "").replace("-", "")
    if validator == "email_ascii":
        good = valid_email(value)
    elif validator == "email_words_ru":
        email = re.sub(r"(?i)[^\S\r\n]+точка[^\S\r\n]+", ".", value)
        email = re.sub(r"(?i)[^\S\r\n]+собака[^\S\r\n]+", "@", email)
        good = email.count("@") == 1 and valid_email(email)
    elif validator == "phone_plus":
        good = re.fullmatch(r"\+[1-9][0-9]{7,14}", value) is not None
    elif validator == "phone_ru":
        good = (
            re.fullmatch(
                r"(?:\+7|8)[ -]?\([0-9]{3}\)[ -]?[0-9]{3}[ -]?[0-9]{2}[ -]?[0-9]{2}", value
            )
            is not None
        )
    elif validator == "phone_words_ru":
        good = valid_phone_words(value)
    else:
        good = (
            re.fullmatch(r"[0-9](?:[ -]?[0-9]){12,18}", value) is not None
            and 13 <= len(digits) <= 19
            and len(set(digits)) > 1
        )
    if not good:
        return "invalid_format"
    if validator == "card_pan" and not luhn(digits):
        return "checksum_failed"
    return "rule_passed"


class RegexDetector:
    engine = "python.re"
    device = "cpu"

    def __init__(self, profile: Profile):
        self.rules = profile.rules
        self.resolve_conflicts = profile.resolve_conflicts
        self.compiled = []
        for rule in self.rules:
            if (
                rule.validator
                not in {
                    "email_ascii",
                    "email_words_ru",
                    "phone_plus",
                    "phone_ru",
                    "phone_ru_v2",
                    "phone_words_ru",
                    "card_pan",
                    "snils_context_ru",
                }
                | STRUCTURED_VALIDATORS
            ):
                raise ConfigurationError(f"regex rule {rule.id}: unknown validator")
            try:
                pattern = re.compile(rule.pattern)
            except re.error:
                raise ConfigurationError(f"regex rule {rule.id}: invalid pattern") from None
            if rule.validator == "phone_words_ru" and "phone" not in pattern.groupindex:
                raise ConfigurationError(f"regex rule {rule.id}: missing phone group")
            self.compiled.append(pattern)

    def detect(self, text: str) -> RegexRun:
        observations = []
        counts = []
        blank = not text or text.isspace()
        for order, (rule, pattern) in enumerate(zip(self.rules, self.compiled, strict=True)):
            count = 0
            if not blank:
                for match in pattern.finditer(text):
                    group = (
                        "entity"
                        if "entity" in pattern.groupindex
                        else ("phone" if rule.validator == "phone_words_ru" else 0)
                    )
                    start, end = match.span(group)
                    if start == end:
                        continue
                    count += 1
                    if len(observations) >= MAX_CANDIDATES:
                        raise TraceLimitError("regex")
                    observations.append(
                        RegexObservation(
                            rule.id,
                            rule.type,
                            order,
                            start,
                            end,
                            validate(text, start, end, rule.validator, self.resolve_conflicts),
                            contextual=rule.validator == "passport_context_ru"
                            or match.start(0) < start
                            or (
                                rule.type == "PHONE"
                                and (
                                    text[start:end].startswith("+")
                                    or text[start:end].casefold().startswith("плюс")
                                )
                            ),
                        )
                    )
            counts.append(RuleCount(rule.id, count))
        return RegexRun(
            tuple(observations),
            RegexMetadata(
                "skipped_blank" if blank else "ok", tuple(counts), self.engine, self.device
            ),
        )
