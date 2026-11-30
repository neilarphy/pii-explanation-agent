import runpy
from pathlib import Path

import pytest

pytest.importorskip("tkinter")

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("as_module", [True, False])
def test_labeler_entry_point_imports_validator(as_module, monkeypatch):
    if as_module:
        namespace = runpy.run_module("scripts.label_judge_kappa")
    else:
        script = ROOT / "scripts" / "label_judge_kappa.py"
        monkeypatch.syspath_prepend(str(script.parent))
        namespace = runpy.run_path(str(script))

    assert namespace["SHEET_DIR"] == ROOT / "data" / "labeling" / "judge-kappa-v1"
    assert namespace["validate"].__module__.split(".")[-1] == "validate_judge_kappa_sheet"
