"""Cation re-check on water (a few seconds of DFT): a stable cation keeps its label, a wrong
stored singlet quarantines the geometry."""

import copy
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyscf")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_cations import recheck  # noqa: E402

from mlipft.dft_label import label_state  # noqa: E402


def test_recheck_water():
    symbols, pos = ["O", "H", "H"], [[0, 0, 0.12], [0, 0.76, -0.48], [0, -0.76, -0.48]]
    s = label_state(symbols, pos, "singlet")
    mo = s.pop("_mo_coeff")
    c = label_state(symbols, pos, "cation", mo)
    c.pop("_mo_coeff")
    rec = {"status": "ok", "symbols": symbols, "positions_A": pos, "states": {"singlet": s, "cation": c}}
    out = recheck(rec)
    assert out["status"] == "ok" and out["states"]["cation"]["stability_rounds"] == [True]
    assert out["states"]["cation"]["energy_Eh"] == pytest.approx(c["energy_Eh"], abs=1e-7)
    assert out["cation_before_check"] is c and rec["states"]["cation"] is c     # input unchanged
    wrong = copy.deepcopy(rec)
    wrong["states"]["singlet"]["energy_Eh"] += 1e-3
    assert recheck(wrong)["status"] == "quarantined"
