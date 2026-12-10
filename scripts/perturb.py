"""Устойчивость к опечаткам и искажениям ввода: искаженные копии своих наборов с точным эталоном.

    uv run python -m scripts.perturb --in data/scenarios/scenarios-v1.jsonl \\
        --kinds typos,translit,spacing,homoglyph --out data/stress/scenarios-v1-noise-v1.jsonl --seed 13
    uv run python -m scripts.perturb --report        # → docs/reports/final/stress-noise.md

Полный план прогона (детектор, агент, сравнение) и оценка цены — `docs/tasks/robustness-plan.md`.

Искажаются только реплики пользователя (direction in): проверяем устойчивость к тому, как человек
набирает текст. Реплики LLM и эталон в них не меняются. Виды искажений:

- typos — опечатка в одном слове каждого имени и адреса эталона и в части прочих русских слов
  длиннее четырех букв (доля TYPO_RATE): две соседние буквы меняются местами, буква выпадает или
  удваивается. Первая и последняя буквы слова не трогаются, цифры тоже;
- translit — имя и почта эталона латиницей (Иван Петров → ivan petrov, «собака» → sobaka);
- spacing — номер эталона типа PHONE_NUMBER, BANK_CARD_NUMBER, PASSPORT_NUMBER, INN, SNILS, OGRN,
  OGRNIP, KPP или MILITARY_ID заново разбит на группы пробелами и дефисами (у телефона еще и
  точками): 89164855707 → 8 916-485 57 07. Цифры те же. Коды (CVC, TOKEN — в том числе SMS),
  IP-адрес и дату не трогаем;
- homoglyph — латинские буквы вместо похожих русских (а→a, о→o, е→e, р→p, с→c, х→x и заглавные)
  в одной-двух буквах каждого фрагмента эталона и в части прочих слов (доля HOMOGLYPH_RATE).

Числа словами отдельным видом не делаем: в «Своих сценариях» уже есть телефон словами (words_phone).

Порядок видов фиксирован (KINDS), каждый вид считает правки по текущему тексту и сразу пересчитывает
офсеты эталона. Правка либо совпадает с фрагментом эталона (новый текст эталона — текст замены),
либо его не задевает (фрагмент только сдвигается). Сборка проверяет, что каждый фрагмент эталона
указывает на свой текст в искаженной реплике.

Случайность — `random.Random(f"{seed}-{id сессии}-{вид}-{реплика}")`: копия диалога не зависит от
порядка строк и других диалогов, повторная сборка совпадает байт в байт. Диалоги без единой правки
в выход не попадают. Копия получает id `<id>-p<seed>`; в session.meta — source_id и список видов
(агент meta не видит), в поле perturbation строки — все правки: вид, реплика, было, стало, тип эталона.

Сравнение (`--report`) — парное по фрагментам эталона; методика — в шапке отчета.
"""

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

from backend.agent.cases import build_cases
from scripts.agent_slices import load, ok, share
from scripts.evaluate import load_records

KINDS = ("translit", "typos", "spacing", "homoglyph")  # порядок применения
VARIANTS = {kind: (kind,) for kind in KINDS} | {"noise": KINDS}  # имя файла → виды
RUNS = Path("runs/stress")
# набор → (лог детектора, ответы агента) на чистом тексте; redmadrobot — выборка 80 диалогов,
# чистая версия прогнана заново: в runs/v5-dev ответы только на отобранные находки
SETS = {
    "scenarios-v1": (Path("runs/detector-v5/scenarios-v1.jsonl"), Path("runs/v5-dev/scenarios-v1.jsonl")),
    "hidden-v1": (Path("runs/detector-v5/hidden-v1.jsonl"), Path("runs/v5-dev/hidden-v1.jsonl")),
    "ambiguous-v1": (Path("runs/detector-v5/ambiguous-v1.jsonl"), Path("runs/v5-dev/ambiguous-v1.jsonl")),
    "redmadrobot-80": (RUNS / "logs-redmadrobot-80-clean.jsonl", RUNS / "redmadrobot-80-clean.jsonl"),
}  # fmt: skip
SEED = 13
TYPO_RATE = 0.15
HOMOGLYPH_RATE = 0.15
CAPS_PER_USD = 700_000

DATA = Path("data/stress")
OUT = Path("docs/reports/final/stress-noise.md")

TYPO_TYPES = {"NAME", "ADDRESS"}
TRANSLIT_TYPES = {"NAME", "EMAIL"}
NUMBER_TYPES = {
    "PHONE_NUMBER", "BANK_CARD_NUMBER", "PASSPORT_NUMBER", "INN", "SNILS", "OGRN", "OGRNIP", "KPP",
    "MILITARY_ID",
}  # fmt: skip

_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]+")
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_NUMBER = re.compile(r"\+?[\d\s().-]+")
HOMOGLYPHS = dict(zip("аоерсхуАОЕРСХВКМНТ", "aoepcxyAOEPCXBKMHT", strict=True))
_TRANSLIT = dict(zip("абвгдеёзийклмнопрстуфыэ", "abvgdeeziyklmnoprstufye", strict=True)) | {
    "ж": "zh", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ю": "yu", "я": "ya",
    "ъ": "", "ь": "",
}  # fmt: skip

Edit = tuple[int, int, str]  # начало, конец, новый текст


# --- виды искажений: (текст реплики, эталон этой реплики, rng) → правки ---------------------


def translit(text: str) -> str:
    out = []
    for ch in text:
        low = ch.lower()
        if low not in _TRANSLIT:
            out.append(ch)
            continue
        lat = _TRANSLIT[low]
        out.append(lat.capitalize() if ch != low else lat)
    return "".join(out)


def typo(word: str, rng: random.Random) -> str:
    """Перестановка, пропуск или удвоение буквы; первая и последняя буквы на месте."""
    i = rng.randrange(1, len(word) - 2)
    op = rng.choice(("swap", "drop", "double"))
    if op == "swap" and word[i] != word[i + 1]:
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def homoglyph(text: str, n: int, rng: random.Random) -> str:
    places = [i for i, ch in enumerate(text) if ch in HOMOGLYPHS]
    chars = list(text)
    for i in rng.sample(places, min(n, len(places))):
        chars[i] = HOMOGLYPHS[chars[i]]
    return "".join(chars)


def regroup(value: str, rng: random.Random, phone: bool = False) -> str:
    """Те же цифры другими группами; у телефона 7/8 может стоять отдельно: 89164855707 → 8 916-485 57 07."""
    prefix = "+" if value.startswith("+") else ""
    digits = re.sub(r"\D", "", value)
    for _ in range(20):
        lead = phone and len(digits) >= 10 and digits[0] in "78" and (prefix or rng.random() < 0.5)
        sizes = [1] if lead else []
        while sum(sizes) < len(digits):
            sizes.append(min(rng.choice((2, 3, 3, 4)), len(digits) - sum(sizes)))
        if len(sizes) > 1 and sizes[-1] == 1:  # одна цифра в конце — к предыдущей группе
            sizes[-2:] = [sizes[-2] + 1]
        if len(sizes) < 2:
            continue
        parts, i = [], 0
        for n in sizes:
            parts.append(digits[i : i + n])
            i += n
        main = rng.choice((" ", " ", "-", ".") if phone else (" ", " ", "-"))
        seps = [main if rng.random() < 0.7 else rng.choice((" ", "-")) for _ in parts[1:]]
        out = (
            prefix
            + parts[0]
            + "".join(sep + part for sep, part in zip(seps, parts[1:], strict=True))
        )
        if out != value:
            return out
    return value


def outside_words(text: str, gold: list[dict]):
    """Слова реплики, которые не пересекаются ни с одним фрагментом эталона."""
    for m in _WORD.finditer(text):
        if not any(m.start() < g["end"] and g["start"] < m.end() for g in gold):
            yield m.start(), m.end(), m.group()


def typos(text: str, gold: list[dict], rng: random.Random) -> list[Edit]:
    edits = []
    for g in gold:
        if g["type"] not in TYPO_TYPES:
            continue
        value = g["text"]
        words = [w for w in _WORD.finditer(value) if len(w.group()) >= 4]
        if words:
            w = rng.choice(words)
            new = value[: w.start()] + typo(w.group(), rng) + value[w.end() :]
            edits.append((g["start"], g["end"], new))
    for start, end, word in outside_words(text, gold):
        long = len(word) >= 5 and _CYRILLIC.match(word) and not word.isupper()
        if long and rng.random() < TYPO_RATE:
            edits.append((start, end, typo(word, rng)))
    return edits


def transliterate(text: str, gold: list[dict], rng: random.Random) -> list[Edit]:
    edits = []
    for g in gold:
        if g["type"] in TRANSLIT_TYPES and _CYRILLIC.search(g["text"]):
            new = translit(g["text"])
            if g["type"] == "EMAIL" or rng.random() < 0.5:  # имя часто пишут строчными
                new = new.lower()
            edits.append((g["start"], g["end"], new))
    return edits


def spacing(text: str, gold: list[dict], rng: random.Random) -> list[Edit]:
    edits = []
    for g in gold:
        value = g["text"]
        if g["type"] not in NUMBER_TYPES or not _NUMBER.fullmatch(value):
            continue
        if sum(ch.isdigit() for ch in value) >= 5:
            new = regroup(value, rng, phone=g["type"] == "PHONE_NUMBER")
            edits.append((g["start"], g["end"], new))
    return edits


def homoglyphs(text: str, gold: list[dict], rng: random.Random) -> list[Edit]:
    edits = [(g["start"], g["end"], homoglyph(g["text"], rng.choice((1, 2)), rng)) for g in gold]
    for start, end, word in outside_words(text, gold):
        if any(ch in HOMOGLYPHS for ch in word) and rng.random() < HOMOGLYPH_RATE:
            edits.append((start, end, homoglyph(word, 1, rng)))
    return edits


TRANSFORMS = {
    "typos": typos,
    "translit": transliterate,
    "spacing": spacing,
    "homoglyph": homoglyphs,
}


# --- применение правок с пересчетом эталона -------------------------------------------------


def apply(text: str, edits: list[Edit], gold: list[dict]) -> str:
    """Текст с правками; офсеты и текст фрагментов эталона (gold реплики) обновляются на месте."""
    edits = sorted(edits)
    for (_, end, _), (start, _, _) in pairwise(edits):
        if start < end:
            raise ValueError(f"правки пересекаются: {edits}")
    for g in gold:
        for start, end, _ in edits:
            inside = (start, end) == (g["start"], g["end"])
            if not inside and start < g["end"] and g["start"] < end:
                raise ValueError(f"правка {start}–{end} режет фрагмент эталона «{g['text']}»")
    out, cursor = [], 0
    for start, end, new in edits:
        out += [text[cursor:start], new]
        cursor = end
    out.append(text[cursor:])
    result = "".join(out)
    for g in gold:
        shift = sum(len(new) - (end - start) for start, end, new in edits if end <= g["start"])
        new = next((n for s, e, n in edits if (s, e) == (g["start"], g["end"])), g["text"])
        g["start"] += shift
        g["end"] = g["start"] + len(new)
        g["text"] = new
        if result[g["start"] : g["end"]] != new:
            raise AssertionError(f"эталон «{new}» не на месте после правки")
    return result


def perturb(row: dict, kinds: tuple[str, ...], seed: int) -> dict | None:
    """Искаженная копия строки набора; None — если ни одной правки не вышло."""
    r = copy.deepcopy(row)
    sid = r["session"]["id"]
    changes = []
    for kind in (k for k in KINDS if k in kinds):
        for m in r["session"]["messages"]:
            if m["direction"] != "in":
                continue
            gold = [g for g in r["gold"] if g["turn"] == m["turn"]]
            rng = random.Random(f"{seed}-{sid}-{kind}-{m['turn']}")
            edits = [
                e for e in TRANSFORMS[kind](m["text"], gold, rng) if m["text"][e[0] : e[1]] != e[2]
            ]
            for start, end, new in sorted(edits):
                g = next((g for g in gold if (g["start"], g["end"]) == (start, end)), None)
                changes.append(
                    {
                        "kind": kind,
                        "turn": m["turn"],
                        "before": m["text"][start:end],
                        "after": new,
                        "gold": g["type"] if g else None,
                    }
                )
            m["text"] = apply(m["text"], edits, gold)
    if not changes:
        return None
    r["session"]["id"] = f"{sid}-p{seed}"
    applied = list(dict.fromkeys(c["kind"] for c in changes))
    r["session"]["meta"] = {**r["session"]["meta"], "source_id": sid, "perturbation": applied}
    r["perturbation"] = {"seed": seed, "kinds": applied, "changes": changes}
    return r


def check(rows: list[dict], sources: list[dict]) -> None:
    """Эталон указывает на свой текст и не потерял фрагментов, id уникальны и не совпадают с
    исходными."""
    ids = Counter(r["session"]["id"] for r in rows)
    if dup := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"id повторяются: {dup[:3]}")
    if clash := set(ids) & {r["session"]["meta"]["source_id"] for r in rows}:
        raise ValueError(f"id копии совпал с исходным: {sorted(clash)[:3]}")
    gold = {r["session"]["id"]: len(r["gold"]) for r in sources}
    for r in rows:
        if len(r["gold"]) != gold[r["session"]["meta"]["source_id"]]:
            raise AssertionError(f"{r['session']['id']}: число фрагментов эталона изменилось")
        turns = {m["turn"]: m["text"] for m in r["session"]["messages"]}
        for g in r["gold"]:
            if turns[g["turn"]][g["start"] : g["end"]] != g["text"]:
                raise AssertionError(f"{r['session']['id']}: эталон «{g['text']}» не на месте")


def build(args) -> int:
    kinds = tuple(k.strip() for k in args.kinds.split(",") if k.strip())
    if unknown := set(kinds) - set(KINDS):
        raise SystemExit(f"неизвестные виды: {sorted(unknown)}; есть {', '.join(KINDS)}")
    rows = [json.loads(line) for line in args.src.read_text("utf-8").splitlines() if line.strip()]
    # лог детектора → строка набора
    rows = [{k: v for k, v in r.items() if k != "log"} for r in rows]
    if args.sample:
        keep = set(random.Random(args.seed).sample(range(len(rows)), args.sample))
        rows = [r for i, r in enumerate(rows) if i in keep]
    if args.clean_out:
        args.clean_out.parent.mkdir(parents=True, exist_ok=True)
        args.clean_out.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8", newline="\n"
        )
    out = [p for r in rows if (p := perturb(r, kinds, args.seed)) is not None]
    check(out, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), "utf-8", newline="\n"
    )
    by_kind = Counter(c["kind"] for r in out for c in r["perturbation"]["changes"])
    in_gold = sum(c["gold"] is not None for r in out for c in r["perturbation"]["changes"])
    print(
        f"{args.out}: диалогов {len(out)} из {len(rows)}, правок {sum(by_kind.values())} "
        f"(в эталоне {in_gold}): {dict(by_kind)}"
    )
    return 0


# --- парное сравнение прогонов ----------------------------------------------------------------


def spans(logs: Path, answers: Path, partial: bool = False) -> tuple[dict, dict[str, list[dict]]]:
    """(id исходной сессии, номер фрагмента эталона) → (нашел детектор, под маской после агента)
    для фрагментов pii/sensitive в репликах пользователя; и ответы агента по исходным сессиям.
    partial — агент разбирал не все находки (run_set --classes): находки без ответа пропускаем."""
    by_case = {r["case_id"]: r for r in load(str(answers))}
    out, rows = {}, {}
    for _, session, log, gold in load_records(logs):
        source = session.meta.get("source_id", session.id)
        users = {m.turn for m in session.messages if m.direction == "in"}
        cases = build_cases(log, session)
        if partial:
            cases = [c for c in cases if c.id in by_case]
        if missing := [c.id for c in cases if c.id not in by_case]:
            raise ValueError(f"{answers}: нет ответов агента на {len(missing)}: {missing[:3]}")
        rows[source] = [by_case[c.id] for c in cases]
        for i, g in enumerate(gold):
            if g.turn not in users or g.category == "none":
                continue
            hit = [c for c in cases if c.turn == g.turn and c.start < g.end and g.start < c.end]
            found = any(
                e.turn == g.turn and e.start < g.end and g.start < e.end for e in log.entities
            )
            masked = any(
                by_case[c.id]["got"] != "false_positive"
                if c.kind == "entity"
                else by_case[c.id]["got"] in ("missed_pii", "uncertain")
                for c in hit
            )
            out[source, i] = (found, masked)
    return out, rows


def paired(clean: dict, noisy: dict, field: int) -> tuple[int, int, int, int]:
    """Чисто, искажено, потерял, нашел — по одним и тем же фрагментам эталона."""
    keys = sorted(noisy)
    return (
        sum(clean[k][field] for k in keys),
        sum(noisy[k][field] for k in keys),
        sum(clean[k][field] and not noisy[k][field] for k in keys),
        sum(noisy[k][field] and not clean[k][field] for k in keys),
    )


ABOUT = """# Стресс-тест: опечатки и искажения ввода

## Зачем

Детектор в работе видит текст таким, каким его набрал человек: с опечатками, латиницей, номерами в
любом формате. Правила и модель настраивались на аккуратном тексте. Проверяем три вещи: сколько ПДн
детектор теряет на неаккуратном вводе; возвращает ли их агент своим поиском пропусков; не начинает ли
агент ошибаться в вердиктах.

## Что искажали

Тот же детектор (v5) и замороженный агент (`agent-final`). Искажаются только реплики пользователя,
реплики бота не меняются. Эталон пересчитан и указывает на искаженный текст: «Hевинoмысск» с
латинскими H и o по-прежнему адрес, который надо скрыть.

| Вид | Что меняется | Пример из наборов | Какую ситуацию моделирует |
|---|---|---|---|
| Опечатки | В каждом имени и адресе эталона и в 15 % прочих русских слов длиннее четырех букв: две соседние буквы меняются местами, буква выпадает или удваивается. Первая и последняя буквы и цифры не меняются | Natalya → Natlaya, Wakefield → Waekfield | Быстрый набор с телефона без проверки |
| Латиница | Имя и почта эталона пишутся латиницей | Ольга Лебедева → olga lebedeva | Другая раскладка, привычка писать латиницей |
| Разбивка номеров | Номер телефона, карты, паспорта, ИНН, СНИЛС, ОГРН, ОГРНИП, КПП, военного билета заново разбит на группы пробелами и дефисами, телефон еще и точками. Цифры те же. Коды, IP-адреса и даты не трогаем | 8 932 974 13 63 → 8.932.9741.363; 000 111 222 33 → 0001 112-22-33 | Номера пишут как удобно, а правила детектора ждут привычный формат |
| Латинские буквы вместо русских | Одна-две буквы в каждом фрагменте эталона и 15 % прочих слов: а, о, е, р, с, х, у и заглавные А, О, Е, Р, С, Х, В, К, М, Н, Т | серия военного билета ЕЖ → EЖ (E латинская); Невинномысск → Hевинoмысск | Смешанная раскладка, а также намеренный обход фильтра: глазу подмена не видна |
| Все вместе | Четыре вида в одном диалоге | — | Худший случай; прогон агента — только по нему |

Наборы: свои сценарии (scenarios-v1, 65 диалогов), hidden-v1 (35), ambiguous-v1 (15) и 80
случайных диалогов открытого redmadrobot: свои наборы синтетические, redmadrobot — внешние данные с
другим языком. Копии собираются детерминированно (seed 13), правила — docstring `scripts/perturb.py`,
команды и цена — `docs/tasks/robustness-plan.md`.

Чего не проверяли: искажения сгенерированы по правилам, а не собраны у людей; каждый вид отдельно не
прогоняли (около 1.6 млн капсов), поэтому вклад вида виден только по разбору потерь в
`docs/iterations.md`; числа словами отдельно не искажали (телефон словами есть в своих сценариях);
промпт-инъекции — отдельная проверка.

## Результат
"""


def report(args) -> int:
    lines = [
        ABOUT,
        "Сравнение парное, по фрагментам эталона pii/sensitive в репликах пользователя. Для каждого "
        "фрагмента смотрим, нашел ли его детектор (пересечение с принятой сущностью) и остался ли он "
        "под маской после агента: пересекается с сущностью, которую агент не снял, или с пропуском, "
        "который агент подтвердил или отдал человеку. «Чисто → искажено» — число таких фрагментов в "
        "двух версиях; «потерял / нашел» — фрагменты, которые были и пропали, и наоборот. Точность "
        "агента — по находкам каждой версии отдельно, с интервалами Уилсона: находки двух версий "
        "не совпадают по границам, попарно их не сопоставить.",
        "",
        "| Набор | Искажение | Фрагментов | Детектор нашел | Потерял / нашел | Под маской после "
        "агента | Потерял / нашел | Точность агента, чисто | Точность агента, искажено "
        "| Капсов на находку, медиана | Сбоев |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, (clean_logs, clean_answers) in SETS.items():
        runs = [
            (variant, RUNS / f"logs-{name}-{variant}.jsonl", RUNS / f"{name}-{variant}.jsonl")
            for variant in VARIANTS
        ]
        runs = [r for r in runs if r[1].exists() and r[2].exists()]
        if not runs:
            continue
        clean, clean_rows = spans(clean_logs, clean_answers)
        for variant, logs, answers in runs:
            noisy, noisy_rows = spans(logs, answers)
            if missing := set(noisy) - set(clean):
                raise ValueError(f"{logs}: фрагментов нет в чистом прогоне: {sorted(missing)[:3]}")
            base = [r for s in noisy_rows for r in clean_rows[s] if r["got"] != "ошибка"]
            rows = [r for rs in noisy_rows.values() for r in rs]
            good = [r for r in rows if r["got"] != "ошибка"]
            caps = sorted(
                t["cost"] * CAPS_PER_USD
                for r in good
                if (t := r.get("telemetry") or {}).get("cost")
            )
            median = f"{caps[len(caps) // 2]:,.0f}".replace(",", " ") if caps else "—"
            cells = [name, variant, str(len(noisy))]
            for field in (0, 1):  # детектор нашел, под маской после агента
                was, now, lost, gained = paired(clean, noisy, field)
                cells += [f"{was} → {now}", f"{lost} / {gained}"]
            cells += [share(sum(map(ok, base)), len(base)), share(sum(map(ok, good)), len(good))]
            cells += [median, str(len(rows) - len(good))]
            lines.append("| " + " | ".join(cells) + " |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", "utf-8", newline="\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--in", dest="src", type=Path, help="набор data/scenarios/*.jsonl или лог детектора"
    )
    parser.add_argument("--sample", type=int, help="случайные N диалогов (по --seed)")
    parser.add_argument("--clean-out", type=Path, help="куда записать неискаженную выборку")
    parser.add_argument("--kinds", default=",".join(KINDS), help=f"через запятую из {KINDS}")
    parser.add_argument("--out", type=Path, help="например data/stress/<набор>-noise-v1.jsonl")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--report", action="store_true", help="сравнить прогоны → отчет")
    parser.add_argument("--report-out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.report:
        args.out = args.report_out
        return report(args)
    if not (args.src and args.out):
        parser.error("нужны --in и --out (или --report)")
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
