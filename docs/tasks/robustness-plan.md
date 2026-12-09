# Устойчивость к опечаткам и искажениям ввода: план прогона

На контрольной точке заявлена проверка устойчивости к опечаткам и искажениям ввода. Здесь — что для
нее готово, какими командами ее прогнать и сколько это стоит. Детектор и агент пока не запускались.

## Что готово

`scripts/perturb.py` строит искаженные копии своих наборов кодом, без LLM. Искажаются только реплики
пользователя; эталон после каждой правки пересчитывается и указывает ровно на искаженный текст ПДн.
Виды искажений и правила — в docstring скрипта, проверки — `tests/test_perturb.py`.

Собраны копии `scenarios-v1` и `hidden-v1` (seed 13), лежат в `data/stress/`:

| Файл | Виды | Диалогов | Правок | Из них в эталоне |
|---|---|---|---|---|
| `scenarios-v1-noise-v1.jsonl` | все четыре | 65 из 65 | 427 | 114 |
| `scenarios-v1-typos-v1.jsonl` | опечатки | 58 из 65 | 151 | 12 |
| `scenarios-v1-translit-v1.jsonl` | латиница | 11 из 65 | 11 | 11 |
| `scenarios-v1-spacing-v1.jsonl` | разбивка номеров | 45 из 65 | 80 | 80 |
| `scenarios-v1-homoglyph-v1.jsonl` | латинские буквы вместо русских | 62 из 65 | 198 | 22 |
| `hidden-v1-noise-v1.jsonl` | все четыре | 35 из 35 | 243 | 80 |
| `hidden-v1-typos-v1.jsonl` | опечатки | 32 из 35 | 96 | 35 |
| `hidden-v1-translit-v1.jsonl` | латиница | 20 из 35 | 20 | 20 |
| `hidden-v1-spacing-v1.jsonl` | разбивка номеров | 5 из 35 | 5 | 5 |
| `hidden-v1-homoglyph-v1.jsonl` | латинские буквы вместо русских | 35 из 35 | 140 | 40 |

test-v1 не искажали: набор заморожен под финальный прогон.

Четыре копии scenarios-v1 (typos, spacing, homoglyph, noise) содержат синтетические токены `sk_live_`
из сценария secrets. gitleaks пропускает такие токены только в `data/scenarios/`, поэтому, пока
исключение в `.gitleaks.toml` не расширено на `data/stress/`, эти файлы в репозитории нет. Они
собираются заново и совпадают байт в байт с проверенными тестом:

```bash
for v in typos translit spacing homoglyph; do
  uv run python -m scripts.perturb --in data/scenarios/scenarios-v1.jsonl --kinds $v \
      --out data/stress/scenarios-v1-$v-v1.jsonl --seed 13
done
uv run python -m scripts.perturb --in data/scenarios/scenarios-v1.jsonl \
    --kinds typos,translit,spacing,homoglyph --out data/stress/scenarios-v1-noise-v1.jsonl --seed 13
```

## Команды

Детектор — тот же, что в финале (`docs/final-protocol.md`): профиль `pii-ru-en-v5`, сервис на GPU.
Агент — замороженный (`agent-final`): перед запуском `git diff agent-final -- backend/` должен быть
пустым. Ответы агента на чистые наборы уже есть (`runs/v5-dev/`), повторно их не считаем.

```bash
P=N:/pii-runtime/detectors/backend/detectors/config/profile.toml   # профиль pii-ru-en-v5
URL=http://127.0.0.1:8010/v1/detect

# 0. Сервис — тот же детектор: на чистом наборе находки совпадают с runs/detector-v5/.
#    Если различаются сущности (а не последние знаки score) — стоп, поднят не тот детектор.
uv run python -m scripts.run_detector --scenarios data/scenarios/scenarios-v1.jsonl --profile $P \
    --url $URL --out runs/stress/logs-scenarios-v1-clean.jsonl
cmp runs/stress/logs-scenarios-v1-clean.jsonl runs/detector-v5/scenarios-v1.jsonl

# 1. Детектор на всех искаженных копиях: GPU, несколько минут, LLM не нужна.
for s in scenarios-v1 hidden-v1; do for v in noise typos translit spacing homoglyph; do
  uv run python -m scripts.run_detector --scenarios data/stress/$s-$v-v1.jsonl --profile $P \
      --url $URL --out runs/stress/logs-$s-$v.jsonl
done; done

# 2. Агент сначала на копиях со всеми искажениями. --dry-run — точное число находок до трат.
for s in scenarios-v1 hidden-v1; do
  uv run python -m scripts.run_set --logs runs/stress/logs-$s-noise.jsonl --out runs/stress/$s-noise.jsonl --dry-run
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

Сравнение идет по фрагментам эталона pii/sensitive в репликах пользователя: нашел ли их детектор на
чистом и искаженном диалоге и остались ли они под маской после агента; сколько потеряно и сколько
добавилось. Точность агента считается по находкам каждой версии отдельно: на искаженном тексте
детектор дает другие находки, попарно их не сопоставить.

## Цена

Детектор работает на своей GPU и LLM не тратит. Агент — около 2 000 капсов на находку (`docs/costs.md`:
2 251 на `v5-dev/scenarios-v1`, 1 860 на `v5-dev/hidden-v1`, 2 044 на `final/test-v1`). Число находок
ниже — по чистым прогонам тех же диалогов; на искаженном тексте детектор может найти больше или
меньше, поэтому закладываем запас 20 % и смотрим `--dry-run`.

| Прогон агента | Находок, оценка | Капсов, млн |
|---|---|---|
| scenarios-v1, все искажения | 261 | ≈ 0.59 |
| hidden-v1, все искажения | 102 | ≈ 0.19 |
| scenarios-v1, четыре вида по отдельности | 241 + 50 + 190 + 252 = 733 | ≈ 1.65 |
| hidden-v1, четыре вида по отдельности | 93 + 52 + 16 + 102 = 263 | ≈ 0.49 |

Шаги 2 и 4 — около 0.8 млн капсов, с запасом 1 млн. Все пять копий обоих наборов — около 2.9 млн.

Для сравнения в объеме scenarios-v1 + test-v1 (если команда решит исказить и test-v1): одна копия со
всеми искажениями — 261 + 271 = 532 находки × ≈ 2 000 ≈ 1.1 млн капсов (по фактическим ценам наборов
0.59 + 0.55 = 1.14 млн); все пять копий — около 4.3 млн.
