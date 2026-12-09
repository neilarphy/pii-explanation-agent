# scripts

Скрипты скачивания данных и запуска оценки.
Зона: общая.

- `detector_metrics.py` — метрики детектора во всех схемах по логам `runs/detector/` → `docs/reports/metrics/detector.md`.
- `detector_compare.py` — две версии детектора на одних наборах: F1 и ошибки по адресатам (модель, правило) «до / после» → `docs/reports/metrics/detector-<old>-<new>-compare.md` (путь задает `--out`).
- `agent_slices.py` — точность агента с интервалами, бейзлайн и срезы по сохраненным ответам → `docs/reports/metrics/agent.md`.
