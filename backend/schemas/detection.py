"""Лог детектора по сессии: поля как в трейсе сервиса backend/detectors, плюс номер реплики."""

from typing import Literal

from pydantic import Field

from backend.schemas._base import StrictModel

Reason = Literal[
    "model_threshold_passed",
    "below_model_threshold",
    "rule_passed",
    "invalid_boundary",
    "invalid_format",
    "checksum_failed",
    # с детектора v4: контекст вокруг значения не подходит к правилу; значение забрало правило точнее
    "context_mismatch",
    "superseded_by_specific_rule",
]

# Типы детектора, которые для политики, проверок кодом и сверки с эталоном — один тип. Детектор v5
# выделяет ИНН и СНИЛС правилами в свои типы, а модель и эталоны наборов знают только NATIONAL_ID.
# Профиль v6 добавил ОГРНИП, CVC и коды/токены: ОГРНИП — номер человека-предпринимателя, CVC и
# TOKEN — секреты (у агента и в проверках кодом это NATIONAL_ID и SECRET).
# Исходный тип остается в логе, ответе и сводке: он точнее говорит, какое правило сработало.
TYPE_FAMILY = {
    "INN": "NATIONAL_ID",
    "SNILS": "NATIONAL_ID",
    "OGRNIP": "NATIONAL_ID",
    "CVC": "SECRET",
    "TOKEN": "SECRET",
}


def type_family(pii_type: str) -> str:
    """Тип, к которому сводится тип детектора (INN → NATIONAL_ID); остальные — как есть."""
    return TYPE_FAMILY.get(pii_type, pii_type)


class Candidate(StrictModel):
    """Кандидат от модели или регулярки, принятый или отклонённый, с причиной."""

    id: str
    turn: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    type: str
    source: Literal["model", "regex"]
    decision: Literal["accepted", "rejected"]
    reason: Reason
    entity_id: str | None
    score: float | None = Field(default=None, ge=0, le=1)
    rule_id: str | None = None
    raw_label: str | None = None


class Entity(StrictModel):
    """Найденная сущность ПДн: принятые кандидаты с одинаковыми спаном и типом."""

    id: str
    turn: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    type: str
    candidate_ids: list[str]


class ModelConfig(StrictModel):
    """NER-модель и её пороги: ниже emit кандидат не выдаётся, ниже accept — отклоняется."""

    id: str
    emit_threshold: float = Field(ge=0, le=1)
    accept_threshold: float = Field(ge=0, le=1)
    labels: list[str]


class RuleConfig(StrictModel):
    """Регулярка из профиля детектора."""

    id: str
    type: str
    pattern: str
    validator: str


class DetectionLog(StrictModel):
    """Лог срабатываний по сессии и снимок профиля детектора в момент проверки."""

    session_id: str
    profile: str
    policy_version: str
    model: ModelConfig
    rules: list[RuleConfig]
    entities: list[Entity]
    candidates: list[Candidate]
