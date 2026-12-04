import type { Finding, Kind, Recommendation, Verdict } from "./api";

export const VERDICT: Record<Verdict, { label: string; short: string }> = {
  false_positive: { label: "Ложное срабатывание", short: "Ложное" },
  missed_pii: { label: "Пропуск детектора", short: "Пропуск" },
  true_pii: { label: "ПДн, детектор прав", short: "ПДн" },
  uncertain: { label: "Агент не уверен", short: "Не уверен" },
  no_issue: { label: "Не ПДн, детектор прав", short: "Не ПДн" },
};

/** Цвет вердикта: оранжевый — ложное, красный — пропуск, зеленый — детектор прав, фиолетовый — не уверен. */
export const VERDICT_TONE: Record<Verdict, string> = {
  false_positive: "fp",
  missed_pii: "missed",
  true_pii: "ok",
  uncertain: "unsure",
  no_issue: "none",
};

/** Цвет решения детектора совпадает с пометкой в переписке: заливка синяя, пунктир серый, волна красная. */
export const KIND_TONE: Record<Kind, string> = {
  entity: "blue",
  rejected: "none",
  scan: "missed",
  llm: "missed",
};

export const DATASET_TONE: Record<string, string> = {
  "test-v1": "amber",
  scenarios: "teal",
  ambiguous: "pink",
  hidden: "none",
  "pii-bench": "cyan",
  redmadrobot: "blue",
};

/** Как читать доли ошибок по набору. Демо — логи детектора v5 и ответы замороженного агента. */
export const DATASET_NOTE: Record<string, string> = {
  "test-v1":
    "отложенный набор: агента заморозили до его получения, здесь ответы единственного прогона. Верный вердикт в 270 из 271 находки.",
  "pii-bench":
    "в демо только сессии из выборки оценки (до 60 находок на каждый ожидаемый вердикт), поэтому ошибок здесь больше, чем по набору в среднем. Остальные находки этих сессий можно разобрать кнопкой «Объяснить».",
  redmadrobot:
    "то же: сессии из выборки оценки, агент совпал с эталоном в 90%. Человек вслепую проверил 90 ошибок агента: в 81 прав агент, а набор размечает как ПДн то, что по нашей политике ими не считается (город без улицы, почта компании).",
  hidden: "набор собран для поиска невидимых ПДн: срабатываний детектора в нем немного.",
  scenarios:
    "разобраны все находки, но диалоги собраны так, чтобы детектор ошибался: доля ошибок здесь выше, чем в живом трафике.",
};

export const KIND: Record<Kind, string> = {
  entity: "Детектор принял",
  rejected: "Детектор отклонил",
  scan: "Детектор не заметил, нашел код",
  llm: "Никто не заметил, нашла модель",
};

export const CATEGORY = { pii: "Персональные данные", sensitive: "Секрет", none: "Не чувствительные данные" };

export const REC_KIND: Record<Recommendation["kind"], string> = {
  threshold: "Порог",
  pattern: "Правило",
  allowlist: "Исключение",
  retrain: "Дообучение модели",
  ticket: "Задача человеку",
};

export const DATASET: Record<string, string> = {
  "test-v1": "test-v1",
  scenarios: "Свои сценарии",
  ambiguous: "Спорные числа",
  hidden: "Трудные ПДн",
  "pii-bench": "pii-bench",
  redmadrobot: "redmadrobot",
};

export const REASON: Record<string, string> = {
  model_threshold_passed: "прошел порог модели",
  below_model_threshold: "ниже порога модели",
  rule_passed: "правило сработало",
  invalid_boundary: "неверные границы",
  invalid_format: "неверный формат",
  checksum_failed: "не сошлась контрольная сумма",
  context_mismatch: "контекст не подходит к правилу",
  superseded_by_specific_rule: "значение забрало более точное правило",
};

/**
 * Ниже этой уверенности ответ помечается «проверьте»: на dev v5 сюда попадает 7 % ответов и около
 * половины ошибок агента. Тот же порог — evaluation/calibration.py:LOW, расчет — docs/reports/metrics.
 */
export const LOW_CONFIDENCE = 0.9;

export const CAPS_PER_USD = 700_000;

/** Цена 1 млн капсов в рублях: пакет bothub Deluxe, 8.5 млн капсов за 1 500 ₽ (по нему и покупали). */
export const RUB_PER_MILLION_CAPS = 1500 / 8.5;

export function caps(usd: number): string {
  const v = Math.round(usd * CAPS_PER_USD);
  return v.toLocaleString("ru-RU");
}

export function rub(usd: number): string {
  const v = (usd * CAPS_PER_USD * RUB_PER_MILLION_CAPS) / 1e6;
  return `${v.toLocaleString("ru-RU", { maximumFractionDigits: v < 10 ? 2 : 0 })} ₽`;
}

/** Детектор ошибся — это и есть работа для правки профиля. */
export function isError(f: Finding): boolean {
  const v = f.result?.verdict;
  return v === "false_positive" || v === "missed_pii";
}

export function datasetName(name: string): string {
  return DATASET[name] ?? name;
}
