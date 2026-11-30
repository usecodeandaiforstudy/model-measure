"""Tests for capacity_lens.manifold. Exact arithmetic; the caveats are part of the contract."""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from capacity_lens.manifold import (BAND_EPS, OVERSTATEMENT, band_tolerance, corrected_gain, decompose_delta,
                                    selftest)


def test_decompose_terms_are_exact():
    r = decompose_delta(0.60, 0.10, 0.02)
    assert abs(r["delta_sel"] - 0.50) < 1e-12
    assert abs(r["delta_approx"] - 0.08) < 1e-12
    assert abs(r["delta"] - 0.58) < 1e-12


def test_identity_closes():
    r = decompose_delta(0.7, 0.3, 0.1)
    assert r["identity_residual"] < 1e-12


def test_independence_is_flagged_false():
    r = decompose_delta(0.6, 0.2, 0.1)
    assert r["independent_terms_supported"] is False
    assert "refutation" in r and "18" in r["refutation"]


def test_ordering_ok_false_when_manifold_search_fails():
    # manifold-best WORSE than ERM means the constrained search failed
    assert decompose_delta(0.5, 0.6, 0.1)["ordering_ok"] is False
    assert decompose_delta(0.6, 0.5, 0.1)["ordering_ok"] is True


def test_decompose_rejects_nonfinite():
    for bad in (float("nan"), float("inf")):
        try:
            decompose_delta(bad, 0.1, 0.0)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_corrected_gain_uses_measured_factor():
    r = corrected_gain(0.45)
    assert abs(r["corrected_gain"] - 0.45 / OVERSTATEMENT) < 1e-12
    assert r["measured"] is True


def test_corrected_gain_rejects_bad_factor():
    try:
        corrected_gain(0.5, factor=1.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_band_tolerance_exact():
    r = band_tolerance(0.004, 0.10)
    assert abs(r["band_threshold"] - 0.0044) < 1e-12 and BAND_EPS == 0.10


def test_band_tolerance_rejects_negative():
    try:
        band_tolerance(-1.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_zero_sel_when_erm_is_manifold_best():
    r = decompose_delta(0.3, 0.3, 0.1)
    assert abs(r["delta_sel"]) < 1e-12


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
