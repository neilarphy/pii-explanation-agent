"""Бейзлайны без LLM: тот же вердикт, что у агента, но без модели.

Агент — объяснятор: вердикт у него идет вместе с объяснением, цитатами и рекомендацией, а бейзлайн
дает только вердикт. Поэтому сравниваем точность вердикта: сколько добавляет LLM поверх того, что
код и так знает о находке.

- «детектор прав» (`scripts.agent_slices.AGREE`) — всегда соглашаться с детектором;
- `mask_all` — маскировать все, на что указали детектор или код: самый осторожный фильтр;
- `by_score` — порог по score модели детектора: принятую моделью находку со score ниже порога
  снимаем, отклоненного кандидата со score не ниже порога поднимаем; находки правил и кода не трогаем.
  Порог подбирается на тех же находках (`best_threshold`) — это верхняя граница бейзлайна;
- `rules` — детектор и проверки кодом, которые агент получает как факты (контрольные суммы, форматы,
  «слово вместо значения», реквизиты организации, общие ящики и 8-800, значение целиком вокруг
  фрагмента и склейка по репликам), но решение принимает сам код.

Ни один бейзлайн не отвечает «не уверен»: на спорных находках они ошибаются по построению.
"""

import re

from backend.agent.cases import Case
from backend.agent.checks import format_check, identify, names_a_type
from backend.agent.prompt import enclosing_value, joined_value
from backend.schemas import Category, Session
from evaluation.agent_metrics import not_personal_by_policy


def mask_all(case: Case) -> str:
    return "true_pii" if case.kind == "entity" else "missed_pii"


THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(4, 20))  # 0.20 … 0.95


def model_score(case: Case) -> float | None:
    """Лучший score модели среди кандидатов находки; None — модель находку не выдавала."""
    scores = [c.score for c in case.candidates if c.source == "model" and c.score is not None]
    return max(scores) if scores else None


def by_score(kind: str, score: float | None, ruled: bool, threshold: float) -> str:
    """Вердикт по порогу score; ruled — находку принял регэксп с валидатором."""
    if kind == "entity":
        if ruled or score is None:
            return "true_pii"
        return "true_pii" if score >= threshold else "false_positive"
    if kind == "rejected" and score is not None and score >= threshold:
        return "missed_pii"
    return (
        "no_issue" if kind == "rejected" else "missed_pii"
    )  # находки кода — как «маскировать всё»


def best_threshold(rows: list[tuple[str, float | None, bool, str]]) -> tuple[float, int]:
    """rows — (вид, score, ruled, эталон); порог с наибольшим числом верных и это число."""
    return max(
        ((t, sum(by_score(k, s, r, t) == e for k, s, r, e in rows)) for t in THRESHOLDS),
        key=lambda x: (x[1], -abs(x[0] - 0.5)),  # при равенстве — ближе к штатному порогу 0.5
    )


def _code_says_personal(case: Case, session: Session) -> bool | None:
    """True/False — код узнал значение и знает его категорию; None — коду нечего сказать."""
    if found := identify(case.text):
        return found[0].category != Category.NONE
    if whole := enclosing_value(case, session):
        return whole[1].category != Category.NONE
    if joined := joined_value(case, session):
        return joined.check.category != Category.NONE
    return None


def rules(case: Case, session: Session) -> str:
    """Вердикт по правилам кода. Принятую детектором находку снимаем только по явному правилу,
    отклоненную или найденную кодом — поднимаем, только если код узнал значение человека."""
    if case.kind == "entity":
        if names_a_type(case.type, case.text):  # «номер телефона» без самого номера
            return "false_positive"
        if not_personal_by_policy(case.text):  # info@, 8-800, тестовая карта
            return "false_positive"
        # что код узнал о значении целиком (сам фрагмент, значение вокруг, склейка по репликам),
        # сильнее формата фрагмента: «89164» из продиктованного по частям телефона — ПДн
        personal = _code_says_personal(case, session)
        if personal is not None:
            return "true_pii" if personal else "false_positive"  # ИНН-10, ОГРН — реквизиты
        # redmadrobot пишет почту с пробелами («a2logistick @ yandex . ru»): формат проверяем без них,
        # иначе бейзлайн теряет настоящие адреса из-за токенизации набора, а не из-за правила
        text = re.sub(r"\s+", "", case.text) if case.type == "EMAIL" else case.text
        if format_check(case.type, text) is False:
            return "false_positive"
        return "true_pii"
    if not_personal_by_policy(case.text):
        return "no_issue"
    personal = _code_says_personal(case, session)
    if case.kind == "scan":  # код сам нашел значение: снимаем только реквизиты организации
        return "no_issue" if personal is False else "missed_pii"
    return "missed_pii" if personal else "no_issue"
