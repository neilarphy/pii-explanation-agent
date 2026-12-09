# Устойчивость к опечаткам и искажениям ввода: план прогона

На контрольной точке заявлена проверка устойчивости к опечаткам и искажениям ввода. Здесь — что для
нее готово, какими командами ее прогнать и сколько это стоит. Шаг 2 прогнан 9.12 — итог в [отчете](../reports/final/stress-noise.md).

## Что готово

`scripts/perturb.py` строит искаженные копии своих наборов кодом, без LLM. Искажаются только реплики
пользователя; эталон после каждой правки пересчитывается и указывает ровно на искаженный текст ПДн.
Виды искажений и правила — в docstring скрипта, проверки — `tests/test_perturb.py`.

Собраны копии `scenarios-v1` и `hidden-v1` (seed 13), лежат в `data/stress/`:

| Файл | Виды | Диалогов | Правок | Из них в эталоне |
|---|---|---|---|---|
| `scenarios-v1-noise-v1.jsonl` | все четыре | 65 из 65 | 422 | 109 |
| `scenarios-v1-typos-v1.jsonl` | опечатки | 58 из 65 | 151 | 12 |
| `scenarios-v1-translit-v1.jsonl` | латиница | 11 из 65 | 11 | 11 |
| `scenarios-v1-spacing-v1.jsonl` | разбивка номеров | 40 из 65 | 75 | 75 |
| `scenarios-v1-homoglyph-v1.jsonl` | латинские буквы вместо русских | 62 из 65 | 198 | 22 |
| `hidden-v1-noise-v1.jsonl` | все четыре | 35 из 35 | 243 | 80 |
| `hidden-v1-typos-v1.jsonl` | опечатки | 32 из 35 | 96 | 35 |
| `hidden-v1-translit-v1.jsonl` | латиница | 20 из 35 | 20 | 20 |
| `hidden-v1-spacing-v1.jsonl` | разбивка номеров | 5 из 35 | 5 | 5 |
| `hidden-v1-homoglyph-v1.jsonl` | латинские буквы вместо русских | 35 из 35 | 140 | 40 |

test-v1 не искажали: набор заморожен под финальный прогон.

Копии пересобираются байт в байт (команда — `data/stress/README.md`, проверка — `tests/test_perturb.py`).

## Команды

Детектор — тот же, что в финале (`docs/final-protocol.md`): профиль `pii-ru-en-v5`, сервис на GPU.
Агент — замороженный (`agent-final`): перед запуском
`git diff agent-final -- backend/agent backend/schemas backend/detectors` должен быть пустым.
Ответы агента на чистые наборы уже есть (`runs/v5-dev/`), повторно их не считаем.

```bash
P=N:/pii-runtime/detectors/backend/detectors/config/profile.toml   # профиль pii-ru-en-v5
URL=http://127.0.0.1:8010/v1/detect

# 0. Сервис — тот же детектор: на чистом наборе сущности совпадают с runs/detector-v5/
#    (сравниваем только log.entities, без score). Не совпали — стоп, поднят не тот детектор.
uv run python -m scripts.run_detector --scenarios data/scenarios/scenarios-v1.jsonl --profile $P \
    --url $URL --out runs/stress/logs-scenarios-v1-clean.jsonl
uv run python -c "import json, sys; e = lambda p: [r['log']['entities'] for r in map(json.loads, open(p, encoding='utf-8'))]; sys.exit(e(sys.argv[1]) != e(sys.argv[2]))" \
    runs/stress/logs-scenarios-v1-clean.jsonl runs/detector-v5/scenarios-v1.jsonl && echo совпадает

# 1. Детектор на всех искаженных копиях: GPU, несколько минут, LLM не нужна.
for s in scenarios-v1 hidden-v1; do for v in noise typos translit spacing homoglyph; do
  uv run python -m scripts.run_detector --scenarios data/stress/$s-$v-v1.jsonl --profile $P \
      --url $URL --out runs/stress/logs-$s-$v.jsonl
done; done

# 2а. Сколько находок на копиях со всеми искажениями — без вызовов LLM.
for s in scenarios-v1 hidden-v1; do
  uv run python -m scripts.run_set --logs runs/stress/logs-$s-noise.jsonl --out runs/stress/$s-noise.jsonl --dry-run
done

# 2б. Если находок не больше ≈ 1.2 × оценки (таблица «Цена»: 313 и 122) — запуск агента.
for s in scenarios-v1 hidden-v1; do
  uv run python -m scripts.run_set --logs runs/stress/logs-$s-noise.jsonl --out runs/stress/$s-noise.jsonl \
      --max-caps 700000
done

# 3. Только если на шаге 2 есть потери: агент на копиях по одному виду, чтобы найти причину.
for v in typos translit spacing homoglyph; do
  uv run python -m scripts.run_set --logs runs/stress/logs-scenarios-v1-$v.jsonl \
      --out runs/stress/scenarios-v1-$v.jsonl --max-caps 700000
done

# 4. Парное сравнение с чистыми прогонами → docs/reports/final/stress-noise.md
uv run python -m scripts.perturb --report
```

Сравнение (`--report`) — парное по фрагментам эталона; методика — в шапке отчета.

## Еще два набора (9.12)

Свои наборы синтетические, поэтому добавлены 80 случайных диалогов redmadrobot и `ambiguous-v1`
(копии — `data/stress/README.md`). У redmadrobot чистая выборка прогнана заново: в `runs/v5-dev/` ответы
только на отобранные находки, а парному сравнению нужны все находки диалога.

```bash
uv run python -m scripts.run_detector --scenarios data/stress/redmadrobot-80.jsonl --profile $P \
    --url $URL --out runs/stress/logs-redmadrobot-80-clean.jsonl   # сущности = runs/detector-v5/
for s in redmadrobot-80 ambiguous-v1; do
  uv run python -m scripts.run_detector --scenarios data/stress/$s-noise-v1.jsonl --profile $P \
      --url $URL --out runs/stress/logs-$s-noise.jsonl
done
for s in redmadrobot-80-clean redmadrobot-80-noise ambiguous-v1-noise; do
  uv run python -m scripts.run_set --logs runs/stress/logs-$s.jsonl --out runs/stress/$s.jsonl \
      --max-caps 700000
done
```

Факт: 203 + 216 находок redmadrobot — 1.02 млн капсов (2 328 и 2 559 на находку), 41 находка
`ambiguous-v1` — 0.28 млн (около 6 800 на находку: неоднозначные числа агент разбирает дольше).

## Цена

Детектор работает на своей GPU и LLM не тратит. Агент — около 2 000 капсов на находку (`docs/costs.md`:
2 251 на `v5-dev/scenarios-v1`, 1 860 на `v5-dev/hidden-v1`). Число находок ниже — по чистым прогонам
тех же диалогов; на искаженном тексте детектор может найти больше или меньше, поэтому закладываем
запас 20 % и сверяемся с `--dry-run`.

| Прогон агента | Находок, оценка | Капсов, млн |
|---|---|---|
| scenarios-v1, все искажения | 261 | ≈ 0.59 |
| hidden-v1, все искажения | 102 | ≈ 0.19 |
| scenarios-v1, четыре вида по отдельности | 241 + 50 + 161 + 252 = 704 | ≈ 1.58 |
| hidden-v1, четыре вида по отдельности | 93 + 52 + 16 + 102 = 263 | ≈ 0.49 |

Шаг 2 — около 0.8 млн капсов, с запасом 1 млн. Все пять копий обоих наборов — около 2.9 млн.
