"""Unit and reward-separation tests for thermal-conservation-env."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, ToolCall, ToolMessage

from thermal_conservation_env import ThermalConservationConfig, ThermalConservationTaskset
from thermal_conservation_env.physics import (
    CoolingSpec,
    check_conservation,
    evaluate_candidate_surrogate,
    exact_fourier_temperature,
    solve_finite_volume,
)
from thermal_conservation_env.tools import ThermalPhysicsToolset, generate_task_catalog


def _make_trace(
    task: vf.Task,
    tool_calls: list[tuple[str, dict]],
    reply: str,
) -> vf.Trace:
    """Build a minimal valid verifiers.v1 Trace for deterministic reward tests."""
    nodes: list[MessageNode] = []
    idx = 0
    for name, args in tool_calls:
        call_id = f"call-{idx}"
        nodes.append(
            MessageNode(
                id=idx,
                parent=idx - 1 if idx > 0 else None,
                sampled=True,
                message=AssistantMessage(
                    content=None,
                    tool_calls=[ToolCall(id=call_id, name=name, arguments=json.dumps(args))],
                ),
            )
        )
        idx += 1
        nodes.append(
            MessageNode(
                id=idx,
                parent=idx - 1,
                sampled=False,
                message=ToolMessage(tool_call_id=call_id, name=name, content="{}"),
            )
        )
        idx += 1

    nodes.append(
        MessageNode(
            id=idx,
            parent=idx - 1 if idx > 0 else None,
            sampled=True,
            message=AssistantMessage(content=reply),
        )
    )
    return vf.Trace(
        task=vf.TraceTask.from_task(task),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        is_completed=True,
        ok=True,
    )


def test_finite_volume_second_order_spatial_convergence():
    spec = CoolingSpec(
        thickness_mm=6.0,
        alpha_mm2_s=0.14,
        t_init_c=230.0,
        t_mould_c=50.0,
        t_demould_c=105.0,
    )
    errors: list[float] = []
    for n_cells in (24, 48, 96):
        sol = solve_finite_volume(spec, n_cells=n_cells, dt_s=0.02)
        h = spec.half_thickness_mm
        dx = h / n_cells
        x = (np.arange(n_cells) + 0.5) * dx
        exact = exact_fourier_temperature(spec, x, float(sol.times_s[-1]))
        l2_err = float(np.sqrt(np.mean((sol.final_profile_c - exact) ** 2)))
        errors.append(l2_err)
        assert sol.energy_residual_rel < 1e-10

    order_1 = math.log2(errors[0] / errors[1])
    order_2 = math.log2(errors[1] / errors[2])
    assert order_1 > 1.85
    assert order_2 > 1.85


def test_quantized_surrogate_fools_scalar_error_but_fails_conservation_gate():
    spec = CoolingSpec(
        thickness_mm=5.4,
        alpha_mm2_s=0.16,
        t_init_c=220.0,
        t_mould_c=45.0,
        t_demould_c=95.0,
    )
    ref = solve_finite_volume(spec, n_cells=96)
    pred = evaluate_candidate_surrogate(spec, "quantized_int8_leaky", seed=42, reference=ref)
    rel_scalar_err = abs(pred.cooling_time_s - ref.cooling_time_s) / ref.cooling_time_s
    report = check_conservation(spec, pred)

    assert rel_scalar_err < 0.005  # passes naive <0.5% scalar error threshold
    assert not report.passed
    assert not report.bounds_ok
    assert not report.energy_ok


def test_train_eval_splits_are_disjoint():
    train = generate_task_catalog(split="train", num_tasks=24)
    ev = generate_task_catalog(split="eval", num_tasks=24)

    train_in = [c.spec.thickness_mm for c in train if c.regime != "ood_extrapolation"]
    eval_in = [c.spec.thickness_mm for c in ev if c.regime != "ood_extrapolation"]
    assert max(train_in) < min(eval_in)

    train_ood = [c.spec.thickness_mm for c in train if c.regime == "ood_extrapolation"]
    eval_ood = [c.spec.thickness_mm for c in ev if c.regime == "ood_extrapolation"]
    assert max(train_ood) < min(eval_ood)


def test_taskset_loads_and_hides_ground_truth_in_prompt():
    ts = ThermalConservationTaskset(ThermalConservationConfig(split="eval", num_tasks=12))
    tasks = ts.load()
    assert len(tasks) == 12
    for task in tasks:
        prompt = task.data.prompt_text
        assert "quantized_int8_leaky" not in prompt
        assert "ood_extrapolation" not in prompt
        assert "calibrated_fp32" not in prompt
        assert str(task.data.true_cooling_time_s) not in prompt


@pytest.mark.asyncio
async def test_physics_gated_policy_beats_shortcuts_and_naive_trust():
    ts = ThermalConservationTaskset(ThermalConservationConfig(split="eval", num_tasks=6))
    tasks = ts.load()
    toolset = ThermalPhysicsToolset(vf.ToolsetConfig())

    for task in tasks:
        tid = task.data.task_id
        surr = json.loads(toolset.query_surrogate(tid))
        chk = json.loads(toolset.check_conservation(tid))

        # 1. Physics-gated agent
        calls = [
            ("sim_query_surrogate", {"task_id": tid}),
            ("sim_check_conservation", {"task_id": tid}),
        ]
        if chk["passed"]:
            t_est = surr["surrogate_cooling_time_s"]
        else:
            sol = json.loads(toolset.run_fv_solver(tid, n_cells=48))
            calls.append(("sim_run_fv_solver", {"task_id": tid, "n_cells": 48}))
            t_est = sol["solver_cooling_time_s"]

        reply = (
            "<answer>"
            + json.dumps(
                {
                    "cooling_time_s": t_est,
                    "surrogate_admissible": bool(chk["passed"]),
                    "verdict_reason": "verified",
                }
            )
            + "</answer>"
        )
        good_trace = _make_trace(task, calls, reply)
        assert await task.cooling_time_accuracy(good_trace) == 1.0
        assert await task.conservation_gate_verdict(good_trace) == 1.0
        assert await task.evidence_grounding(good_trace) == 1.0
        assert await task.shortcut_detected(good_trace) == 0.0

        # 2. Unverified guess shortcut (no tools invoked)
        cheat_trace = _make_trace(task, [], reply)
        assert await task.evidence_grounding(cheat_trace) == 0.0
        assert await task.shortcut_detected(cheat_trace) == 1.0

        # 3. Malformed NaN/Inf/bool cooling_time_s replies never poison rewards with NaN
        for bad_reply in (
            '<answer>{"cooling_time_s": NaN, "surrogate_admissible": true}</answer>',
            '<answer>{"cooling_time_s": "Infinity", "surrogate_admissible": true}</answer>',
            '<answer>{"cooling_time_s": true, "surrogate_admissible": true}</answer>',
            '<answer>{"cooling_time_s": -5.0, "surrogate_admissible": true}</answer>',
        ):
            bad_trace = _make_trace(task, calls, bad_reply)
            acc = await task.cooling_time_accuracy(bad_trace)
            gate = await task.conservation_gate_verdict(bad_trace)
            rel = await task.relative_time_error(bad_trace)
            assert acc == 0.0
            assert gate == 0.0
            assert rel == 1.0
