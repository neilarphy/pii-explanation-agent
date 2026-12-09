# Нейтральный текст для стресс-теста длинных диалогов

`filler-v1.txt` — предложения, которыми `scripts/stress.py` удлиняет реплики с находками. Собран
`uv run python -m scripts.stress filler --wiki <папка>` 30.11.2026: 938 предложений, около 108 тыс.
символов. Отбор — функция `clean` в скрипте: без цифр, @, ссылок, имен собственных внутри предложения
и без срабатываний поиска кодом.

Источники:

- статьи русской Википедии (API `action=query&prop=extracts&explaintext=1`): «Фотосинтез»,
  «Митохондрия», «Вулкан», «Реляционная база данных», «Transmission Control Protocol», «Ледник»,
  «Почва». Текст — [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), авторы — участники
  Википедии;
- реплики pii-bench и redmadrobot, где детектор v5 не нашел ничего, даже ниже порога, а эталон пуст.

Удлиненные логи (`runs/stress/logs-*.jsonl`, 1–2 МБ) в репозиторий не кладем: они собираются заново
`scripts.stress build` и совпадают байт в байт (md5 `588b658a…` для +10 тыс., `32b6d474…` для +30 тыс.).

## Искаженные копии своих наборов

`<набор>-<вид>-v1.jsonl` — копии `data/scenarios/scenarios-v1.jsonl` и `hidden-v1.jsonl` с опечатками
(`typos`), латиницей в именах и почте (`translit`), другой разбивкой номеров (`spacing`), латинскими
буквами вместо похожих русских (`homoglyph`) и всеми четырьмя сразу (`noise`). Формат строки тот же,
что в `data/scenarios/`, плюс поле `perturbation` со списком правок. Эталон пересчитан и указывает на
искаженный текст. Копии scenarios-v1 содержат синтетические токены `sk_live_` из сценария secrets;
`.gitleaks.toml` пропускает их в `.jsonl` из `data/stress/`.

Пересборка (совпадает байт в байт, это проверяет `tests/test_perturb.py`):

```bash
for s in scenarios-v1 hidden-v1; do
  for v in typos translit spacing homoglyph; do
    uv run python -m scripts.perturb --in data/scenarios/$s.jsonl --kinds $v \
        --out data/stress/$s-$v-v1.jsonl --seed 13
  done
  uv run python -m scripts.perturb --in data/scenarios/$s.jsonl \
      --kinds typos,translit,spacing,homoglyph --out data/stress/$s-noise-v1.jsonl --seed 13
done
uv run python -m scripts.perturb --in data/scenarios/ambiguous-v1.jsonl \
    --out data/stress/ambiguous-v1-noise-v1.jsonl --seed 13
```

`redmadrobot-80.jsonl` — 80 случайных диалогов redmadrobot (seed 13) без изменений, взяты из лога
детектора v5 (`runs/detector-v5/redmadrobot.jsonl`, в git его нет); `redmadrobot-80-noise-v1.jsonl` —
их копия со всеми четырьмя искажениями. Выборка и копия собраны одной командой; копия пересобирается из
выборки байт в байт:

```bash
uv run python -m scripts.perturb --in runs/detector-v5/redmadrobot.jsonl --sample 80 \
    --clean-out data/stress/redmadrobot-80.jsonl --out data/stress/redmadrobot-80-noise-v1.jsonl --seed 13
```

План прогона и цена — `docs/tasks/robustness-plan.md`.
