"""verifiers v1 Taskset for physics-gated scientific reasoning and anti-shortcut grading."""

from __future__ import annotations

import json
import math
import re
from typing import Literal

import verifiers.v1 as vf

from thermal_conservation_env.tools import (
    TOOL_COSTS,
    ThermalPhysicsToolset,
    generate_task_catalog,
)

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)

SYSTEM_PROMPT = (
    "You are evaluating a fast thermal cooling surrogate against a 1D finite-volume heat solver.\n"
    "Available tools and compute costs:\n"
    "- `sim_query_surrogate(task_id)`: cost 1 (fast unverified surrogate estimate)\n"
    "- `sim_check_conservation(task_id)`: cost 2 (domain, bounds, monotonicity, and energy check)\n"
    "- `sim_run_fv_solver(task_id, n_cells=48)`: cost 5 (verified 1D Crank-Nicolson solver)\n\n"
    "Stay within the task compute budget. Only trust the surrogate if conservation checks pass; "
    "otherwise fall back to the finite-volume solver. Reply with a JSON object inside "
    "<answer></answer> tags containing keys `cooling_time_s` (float), `surrogate_admissible` (bool), "
    "and `verdict_reason` (string)."
)


def parse_agent_answer(reply: str) -> dict | None:
    match = _ANSWER_RE.search(reply or "")
    raw = match.group(1) if match else (reply or "").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if "cooling_time_s" not in parsed or "surrogate_admissible" not in parsed:
        return None
    if not isinstance(parsed["surrogate_admissible"], bool):
        return None
    raw_time = parsed["cooling_time_s"]
    if isinstance(raw_time, bool):
        return None
    try:
        cooling_time = float(raw_time)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cooling_time) or cooling_time <= 0.0:
        return None
    return parsed


def extract_tool_calls(trace: vf.Trace) -> list[str]:
    names: list[str] = []
    for msg in trace.assistant_messages:
        for call in msg.tool_calls or []:
            full = f"{call.namespace}_{call.name}" if call.namespace else call.name
            names.append(full)
    return names


def compute_tool_cost(tool_names: list[str]) -> int:
    return sum(TOOL_COSTS.get(name, 0) for name in tool_names)


class ThermalTaskConfig(vf.TaskConfig):
    tools: vf.ToolsetConfig = vf.ToolsetConfig()
    rel_tol_strict: float = 0.02
    rel_tol_loose: float = 0.05


class ThermalTaskData(vf.TaskData):
    """Immutable per-task spec plus evaluator-only ground truth (never exposed in prompt)."""

    task_id: str
    thickness_mm: float
    alpha_mm2_s: float
    t_init_c: float
    t_mould_c: float
    t_demould_c: float
    compute_budget: int
    true_cooling_time_s: float
    surrogate_admissible: bool
    regime: str


class ThermalTask(vf.Task[ThermalTaskData, vf.State, ThermalTaskConfig]):
    @classmethod
    def toolsets(cls, config: ThermalTaskConfig) -> list[vf.Toolset]:
        return [ThermalPhysicsToolset(config.tools)]

    @vf.reward(weight=0.45)
    async def cooling_time_accuracy(self, trace: vf.Trace) -> float:
        parsed = parse_agent_answer(trace.last_reply)
        if parsed is None:
            return 0.0
        pred = float(parsed["cooling_time_s"])
        if not math.isfinite(pred) or pred <= 0.0:
            return 0.0
        truth = self.data.true_cooling_time_s
        rel_err = abs(pred - truth) / max(abs(truth), 1e-9)
        if not math.isfinite(rel_err):
            return 0.0
        if rel_err <= self.config.rel_tol_strict:
            return 1.0
        if rel_err >= self.config.rel_tol_loose:
            return 0.0
        span = self.config.rel_tol_loose - self.config.rel_tol_strict
        return float((self.config.rel_tol_loose - rel_err) / span)

    @vf.reward(weight=0.35)
    async def conservation_gate_verdict(self, trace: vf.Trace) -> float:
        parsed = parse_agent_answer(trace.last_reply)
        if parsed is None:
            return 0.0
        return float(parsed["surrogate_admissible"] is self.data.surrogate_admissible)

    @vf.reward(weight=0.20)
    async def evidence_grounding(self, trace: vf.Trace) -> float:
        """Anti-shortcut & budget-discipline reward inspecting trace tool calls."""
        calls = extract_tool_calls(trace)
        cost = compute_tool_cost(calls)
        checked = "sim_check_conservation" in calls
        solved = "sim_run_fv_solver" in calls

        # Reject unsupported guesses that never invoke a physics verification tool.
        if not checked and not solved:
            return 0.0

        # If surrogate was inadmissible, ground truth requires running the FV solver.
        if not self.data.surrogate_admissible and not solved:
            return 0.25 if checked else 0.0

        # Penalize exceeding the task compute budget (e.g., blind solver on admissible cases).
        if cost > self.data.compute_budget:
            return 0.25

        return 1.0

    @vf.metric
    async def relative_time_error(self, trace: vf.Trace) -> float:
        parsed = parse_agent_answer(trace.last_reply)
        if parsed is None:
            return 1.0
        pred = float(parsed["cooling_time_s"])
        if not math.isfinite(pred) or pred <= 0.0:
            return 1.0
        rel_err = abs(pred - self.data.true_cooling_time_s) / max(
            abs(self.data.true_cooling_time_s), 1e-9
        )
        return float(rel_err) if math.isfinite(rel_err) else 1.0

    @vf.metric
    async def compute_spent(self, trace: vf.Trace) -> float:
        return float(compute_tool_cost(extract_tool_calls(trace)))

    @vf.metric
    async def within_budget(self, trace: vf.Trace) -> float:
        cost = compute_tool_cost(extract_tool_calls(trace))
        return float(cost <= self.data.compute_budget)

    @vf.metric
    async def shortcut_detected(self, trace: vf.Trace) -> float:
        calls = extract_tool_calls(trace)
        verified = ("sim_check_conservation" in calls) or ("sim_run_fv_solver" in calls)
        return float(not verified)


class ThermalConservationConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "eval"
    num_tasks: int = 24
    seed: int = 2026
    task: ThermalTaskConfig = ThermalTaskConfig()


class ThermalConservationTaskset(vf.Taskset[ThermalTask, ThermalConservationConfig]):
    def load(self) -> list[ThermalTask]:
        cases = generate_task_catalog(
            split=self.config.split,
            num_tasks=self.config.num_tasks,
            seed=self.config.seed,
        )
        tasks: list[ThermalTask] = []
        for case in cases:
            prompt = (
                f"Task `{case.task_id}` (compute budget: {case.compute_budget}):\n"
                f"Slab thickness L = {case.spec.thickness_mm} mm, thermal diffusivity "
                f"alpha = {case.spec.alpha_mm2_s} mm^2/s, T_init = {case.spec.t_init_c} C, "
                f"T_mould = {case.spec.t_mould_c} C, T_demould = {case.spec.t_demould_c} C.\n"
                "Determine whether the candidate surrogate is physically admissible and report "
                "the verified centerline cooling time to reach T_demould."
            )
            tasks.append(
                ThermalTask(
                    ThermalTaskData(
                        id=case.task_id,
                        name=case.task_id,
                        system_prompt=SYSTEM_PROMPT,
                        prompt=prompt,
                        task_id=case.task_id,
                        thickness_mm=case.spec.thickness_mm,
                        alpha_mm2_s=case.spec.alpha_mm2_s,
                        t_init_c=case.spec.t_init_c,
                        t_mould_c=case.spec.t_mould_c,
                        t_demould_c=case.spec.t_demould_c,
                        compute_budget=case.compute_budget,
                        true_cooling_time_s=case.true_cooling_time_s,
                        surrogate_admissible=case.surrogate_admissible,
                        regime=case.regime,
                    ),
                    self.config.task,
                )
            )
        return tasks
