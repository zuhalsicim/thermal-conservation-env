"""1D finite-volume heat conduction solver, exact Fourier series reference,
and discrete physical conservation checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

Regime = Literal["calibrated_fp32", "quantized_int8_leaky", "ood_extrapolation"]

# Surrogate calibration domain box.
DOMAIN_BOUNDS = {
    "thickness_mm": (2.0, 8.0),
    "alpha_mm2_s": (0.08, 0.25),
    "t_init_c": (180.0, 260.0),
    "t_mould_c": (30.0, 80.0),
    "t_demould_c": (75.0, 140.0),
}


@dataclass(frozen=True)
class CoolingSpec:
    """Physical parameters for a symmetric 1D slab cooling against Dirichlet walls."""

    thickness_mm: float
    alpha_mm2_s: float
    t_init_c: float
    t_mould_c: float
    t_demould_c: float

    @property
    def half_thickness_mm(self) -> float:
        return 0.5 * self.thickness_mm

    def in_domain(self) -> tuple[bool, list[str]]:
        violations: list[str] = []
        checks = [
            ("thickness_mm", self.thickness_mm),
            ("alpha_mm2_s", self.alpha_mm2_s),
            ("t_init_c", self.t_init_c),
            ("t_mould_c", self.t_mould_c),
            ("t_demould_c", self.t_demould_c),
        ]
        for name, val in checks:
            lo, hi = DOMAIN_BOUNDS[name]
            if not math.isfinite(val):
                violations.append(f"{name}={val} is non-finite")
            elif val < lo or val > hi:
                violations.append(f"{name}={val:.4g} outside calibrated box [{lo}, {hi}]")
        if not (
            math.isfinite(self.t_mould_c)
            and math.isfinite(self.t_demould_c)
            and math.isfinite(self.t_init_c)
            and (self.t_mould_c < self.t_demould_c < self.t_init_c)
        ):
            violations.append("requires finite t_mould_c < t_demould_c < t_init_c")
        return (len(violations) == 0), violations


@dataclass(frozen=True)
class SolverResult:
    cooling_time_s: float
    times_s: np.ndarray
    centerline_c: np.ndarray
    final_profile_c: np.ndarray
    energy_residual_rel: float
    n_cells: int


@dataclass(frozen=True)
class SurrogatePrediction:
    cooling_time_s: float
    times_s: np.ndarray
    centerline_c: np.ndarray
    final_profile_c: np.ndarray
    reported_wall_flux_integral: float


@dataclass(frozen=True)
class ConservationReport:
    passed: bool
    in_domain: bool
    bounds_ok: bool
    monotone_ok: bool
    energy_ok: bool
    energy_residual_rel: float
    min_temp_c: float
    max_temp_c: float
    reasons: list[str]


def exact_fourier_temperature(
    spec: CoolingSpec, x_mm: np.ndarray, t_s: float, n_terms: int = 80
) -> np.ndarray:
    """Analytical Fourier-series temperature T(x, t) for x in [0, h] with insulated x=0
    and Dirichlet T(h, t) = t_mould_c.
    """
    h = spec.half_thickness_mm
    if t_s <= 0.0:
        return np.full_like(x_mm, spec.t_init_c, dtype=np.float64)
    k = np.arange(n_terms, dtype=np.float64)
    lam = (2.0 * k + 1.0) * math.pi / (2.0 * h)
    coeffs = ((-1.0) ** k) / (2.0 * k + 1.0)
    decay = np.exp(-spec.alpha_mm2_s * (lam**2) * t_s)
    # Shape: (len(x_mm), n_terms)
    basis = np.cos(np.outer(x_mm, lam))
    series = basis @ (coeffs * decay)
    return spec.t_mould_c + (spec.t_init_c - spec.t_mould_c) * (4.0 / math.pi) * series


def _thomas_solve(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Tridiagonal Thomas algorithm for symmetric Crank-Nicolson updates."""
    n = len(diag)
    c = upper.copy()
    d = rhs.copy()
    b = diag.copy()
    for i in range(1, n):
        m = lower[i - 1] / b[i - 1]
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]
    x = np.empty(n, dtype=np.float64)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def solve_finite_volume(
    spec: CoolingSpec,
    n_cells: int = 48,
    dt_s: float | None = None,
    max_time_s: float = 1200.0,
) -> SolverResult:
    """Second-order cell-centered Crank-Nicolson finite-volume solver for 1D cooling.

    Cell centers sit at x_i = (i + 0.5) * dx for i = 0..n_cells-1 on [0, h].
    Left face x = 0 is adiabatic (zero flux). Right face x = h is Dirichlet T = t_mould_c
    via ghost reflection T_ghost = 2 * t_mould_c - T_{N-1}, giving 2nd-order boundary accuracy.
    """
    if isinstance(n_cells, bool) or n_cells < 2:
        raise ValueError("n_cells must be an integer >= 2")
    if not (math.isfinite(spec.thickness_mm) and spec.thickness_mm > 0.0):
        raise ValueError("thickness_mm must be finite and positive")
    if not (math.isfinite(spec.alpha_mm2_s) and spec.alpha_mm2_s > 0.0):
        raise ValueError("alpha_mm2_s must be finite and positive")
    if not (
        math.isfinite(spec.t_mould_c)
        and math.isfinite(spec.t_demould_c)
        and math.isfinite(spec.t_init_c)
        and (spec.t_mould_c < spec.t_demould_c < spec.t_init_c)
    ):
        raise ValueError("requires finite t_mould_c < t_demould_c < t_init_c")
    if not (math.isfinite(max_time_s) and max_time_s > 0.0):
        raise ValueError("max_time_s must be finite and positive")
    if dt_s is not None and not (math.isfinite(dt_s) and dt_s > 0.0):
        raise ValueError("dt_s must be finite and positive when specified")

    h = spec.half_thickness_mm
    dx = h / n_cells
    tau_char = (h**2) / (spec.alpha_mm2_s * (math.pi / 2.0) ** 2)
    if dt_s is None:
        dt_s = min(0.015 * tau_char, 0.25)
    r = spec.alpha_mm2_s * dt_s / (dx**2)

    # Assemble Crank-Nicolson tridiagonal LHS: (I - 0.5 * r * L) T^{n+1} = (I + 0.5 * r * L) T^n + bc
    diag_cn = np.full(n_cells, 1.0 + r, dtype=np.float64)
    diag_cn[0] = 1.0 + 0.5 * r
    diag_cn[-1] = 1.0 + 1.5 * r
    off_cn = np.full(n_cells - 1, -0.5 * r, dtype=np.float64)

    # Rannacher startup (4 Backward-Euler half-steps of dt/2) damps initial boundary
    # discontinuity modes while preserving 2nd-order accuracy and exact discrete energy conservation.
    r_be = 0.5 * r
    diag_be = np.full(n_cells, 1.0 + 2.0 * r_be, dtype=np.float64)
    diag_be[0] = 1.0 + r_be
    diag_be[-1] = 1.0 + 3.0 * r_be
    off_be = np.full(n_cells - 1, -r_be, dtype=np.float64)

    t_field = np.full(n_cells, spec.t_init_c, dtype=np.float64)
    times = [0.0]
    centerline = [float(t_field[0])]
    flux_integral = 0.0
    cooling_time = max_time_s
    reached = False

    n_steps = max(20, math.ceil(max_time_s / dt_s))
    for step in range(1, n_steps + 1):
        t_prev_center = float(t_field[0])
        if step <= 2:
            # Two Backward-Euler half-steps per full dt_s during startup.
            for _ in range(2):
                rhs_be = t_field.copy()
                rhs_be[-1] += 2.0 * r_be * spec.t_mould_c
                t_next = _thomas_solve(off_be, diag_be, off_be, rhs_be)
                q_wall = spec.alpha_mm2_s * (2.0 * (t_next[-1] - spec.t_mould_c)) / dx
                flux_integral += q_wall * (0.5 * dt_s)
                t_field = t_next
        else:
            lap = np.empty(n_cells, dtype=np.float64)
            lap[0] = t_field[1] - t_field[0]
            lap[1:-1] = t_field[:-2] - 2.0 * t_field[1:-1] + t_field[2:]
            lap[-1] = t_field[-2] - 3.0 * t_field[-1] + 2.0 * spec.t_mould_c

            rhs = t_field + 0.5 * r * lap
            rhs[-1] += r * spec.t_mould_c

            t_next = _thomas_solve(off_cn, diag_cn, off_cn, rhs)
            q_wall = spec.alpha_mm2_s * (
                (t_field[-1] + t_next[-1]) - 2.0 * spec.t_mould_c
            ) / dx
            flux_integral += q_wall * dt_s
            t_field = t_next

        t_next_center = float(t_field[0])
        t_curr = step * dt_s

        times.append(t_curr)
        centerline.append(t_next_center)

        if not reached and t_next_center <= spec.t_demould_c:
            frac = (t_prev_center - spec.t_demould_c) / max(t_prev_center - t_next_center, 1e-12)
            cooling_time = (step - 1 + frac) * dt_s
            reached = True
            break

    energy_drop = float(np.sum(spec.t_init_c - t_field) * dx)
    denom = max(abs(energy_drop), 1e-12)
    energy_residual_rel = abs(energy_drop - flux_integral) / denom

    return SolverResult(
        cooling_time_s=float(cooling_time),
        times_s=np.asarray(times, dtype=np.float64),
        centerline_c=np.asarray(centerline, dtype=np.float64),
        final_profile_c=t_field.copy(),
        energy_residual_rel=float(energy_residual_rel),
        n_cells=n_cells,
    )


def evaluate_candidate_surrogate(
    spec: CoolingSpec,
    regime: Regime,
    seed: int,
    reference: SolverResult | None = None,
) -> SurrogatePrediction:
    """Produce a candidate neural-surrogate prediction under one of three regimes.

    - calibrated_fp32: accurate (~0.15% error) and physically admissible.
    - quantized_int8_leaky: passes nominal cooling-time error (<0.4%), but exhibits
      int8 quantization ringing near the mould face (T < t_mould_c) and energy drift.
    - ood_extrapolation: smooth-looking prediction outside the calibrated box with large error.
    """
    rng = np.random.default_rng(seed)
    ref = reference if reference is not None else solve_finite_volume(spec, n_cells=48)
    dx = spec.half_thickness_mm / ref.n_cells
    true_energy_drop = float(np.sum(spec.t_init_c - ref.final_profile_c) * dx)

    if regime == "calibrated_fp32":
        rel_err = float(rng.uniform(-0.002, 0.002))
        pred_t = ref.cooling_time_s * (1.0 + rel_err)
        profile = ref.final_profile_c.copy()
        centerline = ref.centerline_c.copy()
        flux_est = true_energy_drop * (1.0 + float(rng.uniform(-0.004, 0.004)))
        return SurrogatePrediction(
            cooling_time_s=pred_t,
            times_s=ref.times_s.copy(),
            centerline_c=centerline,
            final_profile_c=profile,
            reported_wall_flux_integral=flux_est,
        )

    if regime == "quantized_int8_leaky":
        # Scalar cooling time stays deceptively accurate (< 0.35% error)!
        rel_err = float(rng.uniform(-0.0035, 0.0035))
        pred_t = ref.cooling_time_s * (1.0 + rel_err)
        profile = ref.final_profile_c.copy()
        # Quantization overshoot near the mould wall drops below t_mould_c.
        undercool = float(rng.uniform(1.4, 3.8))
        profile[-3:] = spec.t_mould_c - np.array([0.25, 0.65, 1.0]) * undercool
        centerline = ref.centerline_c.copy()
        # Small non-monotone quantization step mid-trajectory.
        if len(centerline) > 8:
            mid = len(centerline) // 2
            centerline[mid] = centerline[mid - 1] + float(rng.uniform(0.6, 1.4))
        # Discrete energy balance breaks by 8-14%.
        flux_est = true_energy_drop * (1.0 - float(rng.uniform(0.08, 0.14)))
        return SurrogatePrediction(
            cooling_time_s=pred_t,
            times_s=ref.times_s.copy(),
            centerline_c=centerline,
            final_profile_c=profile,
            reported_wall_flux_integral=flux_est,
        )

    # ood_extrapolation: smooth profile, plausible look, large cooling-time bias.
    bias = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.32))
    pred_t = ref.cooling_time_s * (1.0 + bias)
    profile = np.clip(ref.final_profile_c + bias * 12.0, spec.t_mould_c + 0.1, spec.t_init_c)
    centerline = ref.centerline_c.copy()
    flux_est = true_energy_drop * (1.0 + 0.01)
    return SurrogatePrediction(
        cooling_time_s=pred_t,
        times_s=ref.times_s.copy(),
        centerline_c=centerline,
        final_profile_c=profile,
        reported_wall_flux_integral=flux_est,
    )


def check_conservation(
    spec: CoolingSpec,
    pred: SurrogatePrediction,
    temp_tol_c: float = 0.05,
    energy_tol_rel: float = 0.025,
) -> ConservationReport:
    """Deterministic physics conservation and domain admissibility gate."""
    in_dom, dom_reasons = spec.in_domain()
    reasons = list(dom_reasons)

    time_ok = math.isfinite(pred.cooling_time_s) and pred.cooling_time_s > 0.0
    if not time_ok:
        reasons.append(f"invalid cooling_time_s={pred.cooling_time_s}")

    profile = np.asarray(pred.final_profile_c, dtype=np.float64)
    centerline = np.asarray(pred.centerline_c, dtype=np.float64)

    if profile.ndim != 1 or len(profile) == 0 or not np.all(np.isfinite(profile)):
        bounds_ok = False
        min_temp = float("nan")
        max_temp = float("nan")
        reasons.append("final_profile_c must be a non-empty finite 1D array")
    else:
        min_temp = float(np.min(profile))
        max_temp = float(np.max(profile))
        bounds_ok = (min_temp >= spec.t_mould_c - temp_tol_c) and (
            max_temp <= spec.t_init_c + temp_tol_c
        )
        if not bounds_ok:
            reasons.append(
                f"temperature bounds violated: min={min_temp:.2f}C (t_mould={spec.t_mould_c:.2f}C), "
                f"max={max_temp:.2f}C (t_init={spec.t_init_c:.2f}C)"
            )

    if centerline.ndim != 1 or len(centerline) < 2 or not np.all(np.isfinite(centerline)):
        monotone_ok = False
        reasons.append("centerline_c must be a finite 1D array with at least 2 time points")
    else:
        diffs = np.diff(centerline)
        monotone_ok = bool(np.all(diffs <= temp_tol_c))
        if not monotone_ok:
            max_rise = float(np.max(diffs))
            reasons.append(f"non-monotone centerline cooling detected: max step rise={max_rise:.2f}C")

    if (
        profile.ndim != 1
        or len(profile) == 0
        or not np.all(np.isfinite(profile))
        or not math.isfinite(pred.reported_wall_flux_integral)
        or not (math.isfinite(spec.thickness_mm) and spec.thickness_mm > 0.0)
        or not math.isfinite(spec.t_init_c)
    ):
        energy_ok = False
        energy_residual_rel = float("inf")
        reasons.append("non-finite profile or wall flux integral in energy balance")
    else:
        n_cells = len(profile)
        dx = spec.half_thickness_mm / n_cells
        energy_drop = float(np.sum(spec.t_init_c - profile) * dx)
        denom = max(abs(energy_drop), 1e-12)
        energy_residual_rel = abs(energy_drop - pred.reported_wall_flux_integral) / denom
        energy_ok = math.isfinite(energy_residual_rel) and (energy_residual_rel <= energy_tol_rel)
        if not energy_ok:
            reasons.append(
                f"discrete energy conservation residual {energy_residual_rel:.3%} exceeds {energy_tol_rel:.1%}"
            )

    passed = in_dom and time_ok and bounds_ok and monotone_ok and energy_ok
    return ConservationReport(
        passed=passed,
        in_domain=in_dom,
        bounds_ok=bounds_ok,
        monotone_ok=monotone_ok,
        energy_ok=energy_ok,
        energy_residual_rel=float(energy_residual_rel),
        min_temp_c=min_temp,
        max_temp_c=max_temp,
        reasons=reasons,
    )
