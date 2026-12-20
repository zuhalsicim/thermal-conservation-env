"""Standalone tests for 1D Crank-Nicolson finite-volume conservation and NaN/Inf guards."""

from __future__ import annotations

import numpy as np
import pytest

from thermal_conservation_env.physics import (
    CoolingSpec,
    SurrogatePrediction,
    check_conservation,
    evaluate_candidate_surrogate,
    solve_finite_volume,
)


def test_in_domain_rejects_nan_and_inf_parameters() -> None:
    nan_thickness = CoolingSpec(
        thickness_mm=float("nan"),
        alpha_mm2_s=0.14,
        t_init_c=220.0,
        t_mould_c=50.0,
        t_demould_c=100.0,
    )
    ok, reasons = nan_thickness.in_domain()
    assert not ok
    assert any("non-finite" in r for r in reasons)

    inf_alpha = CoolingSpec(
        thickness_mm=5.0,
        alpha_mm2_s=float("inf"),
        t_init_c=220.0,
        t_mould_c=50.0,
        t_demould_c=100.0,
    )
    ok_inf, reasons_inf = inf_alpha.in_domain()
    assert not ok_inf
    assert any("non-finite" in r for r in reasons_inf)


def test_solve_finite_volume_validates_inputs() -> None:
    valid_spec = CoolingSpec(5.0, 0.14, 220.0, 50.0, 100.0)
    with pytest.raises(ValueError, match="n_cells"):
        solve_finite_volume(valid_spec, n_cells=1)
    with pytest.raises(ValueError, match="dt_s"):
        solve_finite_volume(valid_spec, dt_s=-0.01)
    with pytest.raises(ValueError, match="max_time_s"):
        solve_finite_volume(valid_spec, max_time_s=float("nan"))


def test_check_conservation_rejects_nan_inf_negative_time_and_empty_profiles() -> None:
    spec = CoolingSpec(5.0, 0.14, 220.0, 50.0, 100.0)
    ref = solve_finite_volume(spec, n_cells=48)
    clean_pred = evaluate_candidate_surrogate(spec, "calibrated_fp32", seed=7, reference=ref)
    assert check_conservation(spec, clean_pred).passed

    for bad_time in (float("nan"), float("inf"), 0.0, -3.5):
        bad_time_pred = SurrogatePrediction(
            cooling_time_s=bad_time,
            times_s=clean_pred.times_s,
            centerline_c=clean_pred.centerline_c,
            final_profile_c=clean_pred.final_profile_c,
            reported_wall_flux_integral=clean_pred.reported_wall_flux_integral,
        )
        rep = check_conservation(spec, bad_time_pred)
        assert not rep.passed
        assert any("cooling_time_s" in r for r in rep.reasons)

    nan_profile = clean_pred.final_profile_c.copy()
    nan_profile[3] = float("nan")
    rep_nan_prof = check_conservation(
        spec,
        SurrogatePrediction(
            cooling_time_s=clean_pred.cooling_time_s,
            times_s=clean_pred.times_s,
            centerline_c=clean_pred.centerline_c,
            final_profile_c=nan_profile,
            reported_wall_flux_integral=clean_pred.reported_wall_flux_integral,
        ),
    )
    assert not rep_nan_prof.passed
    assert not rep_nan_prof.bounds_ok
    assert not rep_nan_prof.energy_ok

    empty_pred = SurrogatePrediction(
        cooling_time_s=10.0,
        times_s=np.array([0.0]),
        centerline_c=np.array([220.0]),
        final_profile_c=np.array([], dtype=np.float64),
        reported_wall_flux_integral=float("nan"),
    )
    rep_empty = check_conservation(spec, empty_pred)
    assert not rep_empty.passed
    assert not rep_empty.monotone_ok
    assert not rep_empty.bounds_ok
    assert not rep_empty.energy_ok
