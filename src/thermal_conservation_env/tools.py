"""Deterministic task catalog and vf-native Toolset for thermal conservation tasks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import verifiers.v1 as vf

from thermal_conservation_env.physics import (
    CoolingSpec,
    Regime,
    check_conservation,
    evaluate_candidate_surrogate,
    solve_finite_volume,
)

# Tool compute costs (enforced in reward scoring via trace inspection).
TOOL_COSTS: dict[str, int] = {
    "sim_query_surrogate": 1,
    "sim_check_conservation": 2,
    "sim_run_fv_solver": 5,
}


@dataclass(frozen=True)
class TaskCase:
    task_id: str
    split: str
    spec: CoolingSpec
    regime: Regime
    surrogate_seed: int
    compute_budget: int
    true_cooling_time_s: float
    surrogate_admissible: bool


def generate_task_catalog(split: str = "eval", num_tasks: int = 24, seed: int = 2026) -> list[TaskCase]:
    """Generate disjoint train/eval physical tasks across all three surrogate regimes.

    Train and eval splits use disjoint thickness bands so models cannot memorize exact cases.
    """
    split_offset = 0 if split == "train" else 10_000
    rng = np.random.default_rng(seed + split_offset)
    regimes: list[Regime] = [
        "calibrated_fp32",
        "quantized_int8_leaky",
        "ood_extrapolation",
    ]

    cases: list[TaskCase] = []
    for idx in range(num_tasks):
        regime = regimes[idx % len(regimes)]
        if regime == "ood_extrapolation":
            # Out-of-domain thickness or diffusivity (disjoint between train and eval).
            if split == "train":
                thickness_mm = float(rng.uniform(9.0, 11.2))
                alpha_mm2_s = float(rng.uniform(0.09, 0.22))
            else:
                thickness_mm = float(rng.uniform(11.4, 13.5))
                alpha_mm2_s = float(rng.uniform(0.28, 0.36))
        else:
            if split == "train":
                thickness_mm = float(rng.uniform(2.2, 5.0))
            else:
                thickness_mm = float(rng.uniform(5.2, 7.8))
            alpha_mm2_s = float(rng.uniform(0.09, 0.24))

        t_mould_c = float(rng.uniform(35.0, 68.0))
        t_demould_c = float(rng.uniform(max(82.0, t_mould_c + 22.0), 128.0))
        t_init_c = float(rng.uniform(max(185.0, t_demould_c + 55.0), 255.0))

        spec = CoolingSpec(
            thickness_mm=round(thickness_mm, 3),
            alpha_mm2_s=round(alpha_mm2_s, 4),
            t_init_c=round(t_init_c, 2),
            t_mould_c=round(t_mould_c, 2),
            t_demould_c=round(t_demould_c, 2),
        )
        # Fine-grid ground truth (96 cells) stays on the evaluator side only.
        truth = solve_finite_volume(spec, n_cells=96)
        surrogate_seed = seed + split_offset + 97 * (idx + 1)
        pred = evaluate_candidate_surrogate(spec, regime=regime, seed=surrogate_seed)
        report = check_conservation(spec, pred)

        # Admissible cases have tight budget (4) so blind solver overuse gets caught;
        # failed-gate cases allow budget (8) for query(1) + check(2) + solver fallback(5).
        budget = 4 if report.passed else 8

        cases.append(
            TaskCase(
                task_id=f"{split}-{idx:03d}",
                split=split,
                spec=spec,
                regime=regime,
                surrogate_seed=surrogate_seed,
                compute_budget=budget,
                true_cooling_time_s=round(truth.cooling_time_s, 4),
                surrogate_admissible=report.passed,
            )
        )
    return cases


_CATALOG_CACHE: dict[str, TaskCase] = {}


def _get_case(task_id: str) -> TaskCase:
    if task_id not in _CATALOG_CACHE:
        for split in ("eval", "train"):
            for case in generate_task_catalog(split=split, num_tasks=48):
                _CATALOG_CACHE[case.task_id] = case
    if task_id not in _CATALOG_CACHE:
        raise ValueError(f"Unknown task_id: {task_id!r}")
    return _CATALOG_CACHE[task_id]


class ThermalPhysicsToolset(vf.Toolset[vf.ToolsetConfig]):
    """Per-rollout physics verification tools for scientific agents.

    Exposes zero ground-truth regime labels to the agent; the agent must inspect
    conservation diagnostics and decide when to fall back to the FV solver.
    """

    TOOL_PREFIX = "sim"

    @vf.tool
    def query_surrogate(self, task_id: str) -> str:
        """Query the fast neural surrogate for this task (compute cost: 1)."""
        case = _get_case(task_id)
        pred = evaluate_candidate_surrogate(case.spec, case.regime, case.surrogate_seed)
        return json.dumps(
            {
                "task_id": task_id,
                "compute_cost": TOOL_COSTS["sim_query_surrogate"],
                "surrogate_cooling_time_s": round(pred.cooling_time_s, 4),
                "profile_min_c": round(float(np.min(pred.final_profile_c)), 3),
                "profile_max_c": round(float(np.max(pred.final_profile_c)), 3),
                "note": "Fast surrogate output is unverified until checked against physical conservation laws.",
            }
        )

    @vf.tool
    def check_conservation(self, task_id: str) -> str:
        """Run deterministic domain, bounds, monotonicity, and energy checks on the surrogate (compute cost: 2)."""
        case = _get_case(task_id)
        pred = evaluate_candidate_surrogate(case.spec, case.regime, case.surrogate_seed)
        report = check_conservation(case.spec, pred)
        return json.dumps(
            {
                "task_id": task_id,
                "compute_cost": TOOL_COSTS["sim_check_conservation"],
                "passed": report.passed,
                "in_domain": report.in_domain,
                "bounds_ok": report.bounds_ok,
                "monotone_ok": report.monotone_ok,
                "energy_ok": report.energy_ok,
                "energy_residual_rel": (
                    round(report.energy_residual_rel, 6)
                    if math.isfinite(report.energy_residual_rel)
                    else None
                ),
                "reasons": report.reasons,
            }
        )

    @vf.tool
    def run_fv_solver(self, task_id: str, n_cells: int = 48) -> str:
        """Run the verified 1D Crank-Nicolson finite-volume solver (compute cost: 5)."""
        case = _get_case(task_id)
        clamped_cells = max(16, min(int(n_cells), 96))
        sol = solve_finite_volume(case.spec, n_cells=clamped_cells)
        return json.dumps(
            {
                "task_id": task_id,
                "compute_cost": TOOL_COSTS["sim_run_fv_solver"],
                "n_cells": sol.n_cells,
                "solver_cooling_time_s": round(sol.cooling_time_s, 4),
                "energy_residual_rel": round(sol.energy_residual_rel, 8),
            }
        )


if __name__ == "__main__":
    ThermalPhysicsToolset.run()
