"""Схемы SemEval-2013, сведение разметок и интервалы — на примерах, посчитанных руками."""

from types import SimpleNamespace

import pytest

from evaluation.pii_bench import GoldSpan
from evaluation.span_eval import (
    VIEWS,
    Span,
    Tally,
    chars,
    evaluate,
    maximal,
    merge_adjacent,
    score,
)
from evaluation.stats import cluster_bootstrap, wilson

PERSON = Span(0, 0, 12, "PERSON")


def outcomes(gold, pred):
    schemes, _ = score(gold, pred)
    return {s: (t.cor, t.inc, t.par, t.mis, t.spu) for s, t in schemes.items()}


def test_exact_match_is_correct_everywhere():
    assert set(outcomes([PERSON], [PERSON]).values()) == {(1, 0, 0, 0, 0)}


def test_exact_bounds_wrong_type():
    got = outcomes([PERSON], [PERSON._replace(label="ADDRESS")])
    assert got == {
        "strict": (0, 1, 0, 0, 0),
        "exact": (1, 0, 0, 0, 0),
        "partial": (1, 0, 0, 0, 0),
        "type": (0, 1, 0, 0, 0),
    }


def test_overlap_same_type_is_partial():
    got = outcomes([PERSON], [Span(0, 0, 4, "PERSON")])
    assert got == {
        "strict": (0, 1, 0, 0, 0),
        "exact": (0, 1, 0, 0, 0),
        "partial": (0, 0, 1, 0, 0),
        "type": (1, 0, 0, 0, 0),
    }
    schemes, _ = score([PERSON], [Span(0, 0, 4, "PERSON")])
    assert schemes["partial"].precision(partial=True) == 0.5


def test_split_name_gives_one_pair_and_one_spurious():
    # «Анна Иванова» одним спаном в эталоне, детектор — двумя; пара — с большим пересечением
    schemes, _ = score([PERSON], [Span(0, 0, 4, "PERSON"), Span(0, 5, 12, "PERSON")])
    t = schemes["type"]
    assert (t.cor, t.spu) == (1, 1)
    assert t.precision() == 0.5 and t.recall() == 1.0
    assert t.f(beta=2) == pytest.approx(5 * 0.5 / (4 * 0.5 + 1))


def test_other_turn_never_matches():
    got = outcomes([PERSON], [PERSON._replace(turn=1)])
    assert got["type"] == (0, 0, 0, 1, 1)


def test_by_label_counts_spurious_under_predicted_type():
    _, by_label = score([PERSON], [Span(0, 20, 25, "EMAIL")])
    assert by_label["PERSON"].mis == 1 and by_label["EMAIL"].spu == 1


def test_merge_adjacent_parts_but_not_across_words():
    text = {0: "Иван Петров и Анна, Москва"}
    spans = [Span(0, 0, 4, "PERSON"), Span(0, 5, 11, "PERSON"), Span(0, 14, 18, "PERSON")]
    assert merge_adjacent(spans, text) == [Span(0, 0, 11, "PERSON"), Span(0, 14, 18, "PERSON")]


def test_maximal_drops_nested_same_type_only():
    spans = [Span(0, 0, 4, "PERSON"), PERSON, Span(0, 0, 4, "ADDRESS")]
    assert set(maximal(spans)) == {PERSON, Span(0, 0, 4, "ADDRESS")}


def test_chars_ignore_spaces():
    text = {0: "Анна Иванова звонила"}
    c = chars([PERSON], [Span(0, 0, 4, "ADDRESS"), Span(0, 13, 20, "PERSON")], text)
    assert (c.tp, c.fp, c.fn) == (4, 7, 7)


def entity(start, end, label):
    return SimpleNamespace(turn=0, start=start, end=end, type=label)


def test_views_differ_on_unannotated_and_out_of_profile_types():
    text = "Анна Иванова, ОМС 1234567890123456, д.р. 01.02.1990"
    session = SimpleNamespace(messages=[SimpleNamespace(turn=0, text=text)])
    gold = (
        GoldSpan(0, 0, 4, "NAME", "Анна", "pii"),
        GoldSpan(0, 5, 12, "NAME", "Иванова", "pii"),
        GoldSpan(0, 18, 34, "OMS", "1234567890123456", "pii"),
    )
    log = SimpleNamespace(entities=[entity(0, 12, "PERSON"), entity(41, 51, "DATE_OF_BIRTH")])
    annotated = {"PERSON"}
    profile, merged, everything, coarse = (
        evaluate([(session, log, gold)], v, annotated) for v in VIEWS
    )
    # профиль: ОМС с итерации 9 — тип профиля (пропуск детектора), дата рождения не размечена — не
    # проверяется; имя разбито в эталоне: «Анна» совпала, «Иванова» — пропуск
    assert profile.schemes["type"].cor == 1 and profile.schemes["type"].mis == 2
    assert profile.by_label["OMS"].mis == 1
    assert profile.schemes["type"].spu == 0
    # склейка: «Анна» + «Иванова» = один спан, совпадает точно; пропуском остается только ОМС
    assert merged.schemes["strict"].cor == 1 and merged.schemes["strict"].mis == 1
    assert merged.by_label["PERSON"].mis == 0
    # все ПДн: ОМС — пропуск, дата рождения — лишнее
    assert everything.by_label["OMS"].mis == 1
    assert everything.by_label["DATE_OF_BIRTH"].spu == 1
    # грубые классы: ОМС — «номер», имя склеено и найдено
    assert coarse.by_label["ИМЯ"].cor == 1 and coarse.by_label["НОМЕР"].mis == 1


def test_coarse_forgives_document_type_confusion():
    text = "права 7712 345678"
    session = SimpleNamespace(messages=[SimpleNamespace(turn=0, text=text)])
    gold = (GoldSpan(0, 6, 17, "DRIVER_LICENSE", "7712 345678", "pii"),)
    log = SimpleNamespace(entities=[entity(6, 17, "PASSPORT")])
    strictest, *_, coarse = (evaluate([(session, log, gold)], v, {"PASSPORT"}) for v in VIEWS)
    # права с итерации 9 — тип профиля: границы те же, тип другой — неверный тип, а не лишнее
    assert strictest.schemes["type"].inc == 1 and strictest.schemes["type"].spu == 0
    assert coarse.schemes["strict"].cor == 1


def test_tally_empty_is_zero():
    assert Tally().f() == 0.0 and Tally().precision() == 0.0


def test_wilson_known_values():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == pytest.approx(1.0)
    assert wilson(0, 0) == (0.0, 1.0)


def test_cluster_bootstrap_constant_statistic():
    assert cluster_bootstrap([1, 1, 1], lambda xs: sum(xs) / len(xs)) == (1.0, 1.0)
