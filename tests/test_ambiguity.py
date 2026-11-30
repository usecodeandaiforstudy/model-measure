"""Tests for capacity_lens.ambiguity. Exact numbers; the bound is arithmetic."""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from capacity_lens.ambiguity import (accuracy_ceiling, ambiguity_floor, ambiguity_needed, check_floor,
                                     error_floor, selftest)


def test_floor_is_half_eta():
    assert abs(ambiguity_floor(0.4)["floor"] - 0.2) < 1e-12


def test_floor_zero_at_zero():
    assert ambiguity_floor(0.0)["floor"] == 0.0


def test_floor_max_half():
    assert abs(ambiguity_floor(1.0)["floor"] - 0.5) < 1e-12


def test_floor_is_unconditional_flag():
    r = ambiguity_floor(0.3)
    assert r["conditional_on_model"] is False and r["n_ambiguous_classes"] == 2


def test_floor_rejects_out_of_range():
    for bad in (-0.1, 1.5):
        try:
            ambiguity_floor(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_inverse_round_trip():
    assert abs(ambiguity_needed(0.2)["eta_required"] - 0.4) < 1e-12


def test_inverse_rejects_above_half():
    try:
        ambiguity_needed(0.6)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_error_floor_with_clean_error():
    # eta=0.4, clean_error=0.1  ->  0.2 + 0.6*0.1 = 0.26
    assert abs(error_floor(0.4, 0.1)["floor"] - 0.26) < 1e-12


def test_error_floor_reduces_to_ambiguity_floor():
    assert abs(error_floor(0.4)["floor"] - ambiguity_floor(0.4)["floor"]) < 1e-12


def test_accuracy_ceiling():
    assert abs(accuracy_ceiling(0.4)["ceiling"] - 0.8) < 1e-12


def test_check_floor_holds():
    r = check_floor([0.21, 0.35], [0.4, 0.4])
    assert r["holds"] is True and r["n_violations"] == 0 and abs(r["margins"][0] - 0.01) < 1e-12


def test_check_floor_detects_violation():
    r = check_floor([0.19], [0.4])
    assert r["holds"] is False and r["n_violations"] == 1 and r["worst_margin"] < 0


def test_check_floor_rejects_length_mismatch():
    try:
        check_floor([0.2], [0.4, 0.5])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_selftest_passes():
    assert selftest()["ok"] is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for f in fns:
        try:
            f(); print(f"  PASS {f.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1; print(f"  FAIL {f.__name__}: {e}")
    print(f"  {len(fns) - bad}/{len(fns)} passed")
    raise SystemExit(1 if bad else 0)
