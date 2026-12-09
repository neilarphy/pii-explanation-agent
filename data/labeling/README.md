# Разметка людьми

- `judge-kappa-v1/` — 60 ответов агента для проверки LLM-судьи ([задача](../../docs/tasks/taisia-1-judge-kappa.md)).
  `sheet.csv` — заполнить и сохранить как `sheet-<имя>.csv`; `key.json` — чей ответ, разметчику не открывать.
- `judge-kappa-v2/` — 60 ответов для проверки судьи по рубрике v2 ([задача](../../docs/tasks/judge-kappa-v2.md),
  [рубрика и выборка](../../docs/judge-rubric-v2.md)). Как в v1: `sheet.csv` — заполнить и сохранить как
  `sheet-<имя>.csv`; `key.json` — набор и признаки отбора, разметчику не открывать.
- `test-v1/` — пример формата замороженного тестового набора ([задача](../../docs/tasks/taisia-2-test-set.md)).
- `operator-study-v1/` — опыт с операторами ([задача](../../docs/tasks/team-4-operator-study.md)).
  `study.html` — участникам; `key.json` — эталон, участникам не отправлять.
- `disagreement-v1/` — ошибки агента на redmadrobot: прав агент или разметка набора ([задача](../../docs/tasks/mikhail-5-disagreement.md)).
  `sheet.csv` — заполнить и сохранить как `sheet-<имя>.csv`; `key.json` добавим после сдачи разметки.
- `gold-check-v1/` — ручная сверка автоэталона test-v1 ([задача](../../docs/tasks/mikhail-6-gold-check.md)).
  Лист появится после получения test-v1; `key.json` добавим после сдачи разметки.

Собрано скриптами `scripts/review.py`, `scripts/testset.py`, `scripts/study.py` из сохраненных ответов
агента (команды — в docstring скриптов).
