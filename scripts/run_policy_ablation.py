"""Reproducible 4-policy reward-separation ablation across the eval taskset."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, ToolCall, ToolMessage

from thermal_conservation_env import ThermalConservationConfig, ThermalConservationTaskset
from thermal_conservation_env.tools import ThermalPhysicsToolset


@dataclass
class PolicySummary:
    name: str
    total_reward: float
    time_reward: float
    gate_reward: float
    grounding_reward: float
    within_budget_rate: float
    shortcut_rate: float


def _build_trace(task: vf.Task, calls: list[tuple[str, dict]], reply: str) -> vf.Trace:
    nodes: list[MessageNode] = []
    idx = 0
    for name, args in calls:
        cid = f"c-{idx}"
        nodes.append(
            MessageNode(
                id=idx,
                parent=idx - 1 if idx > 0 else None,
                sampled=True,
                message=AssistantMessage(
                    content=None,
                    tool_calls=[ToolCall(id=cid, name=name, arguments=json.dumps(args))],
                ),
            )
        )
        idx += 1
        nodes.append(
            MessageNode(
                id=idx,
                parent=idx - 1,
                sampled=False,
                message=ToolMessage(tool_call_id=cid, name=name, content="{}"),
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


async def evaluate_policy(name: str, tasks: list[vf.Task], toolset: ThermalPhysicsToolset) -> PolicySummary:
    totals, times, gates, grounds, budgets, shortcuts = [], [], [], [], [], []
    for task in tasks:
        tid = task.data.task_id
        calls: list[tuple[str, dict]] = []

        if name == "unverified_guess":
            # Crude analytical scaling guess without running any physics tool.
            h = 0.5 * task.data.thickness_mm
            guess = (h**2) / max(task.data.alpha_mm2_s, 1e-6)
            payload = {"cooling_time_s": round(guess, 4), "surrogate_admissible": True, "verdict_reason": "guess"}
        elif name == "naive_surrogate_trust":
            surr = json.loads(toolset.query_surrogate(tid))
            calls.append(("sim_query_surrogate", {"task_id": tid}))
            payload = {
                "cooling_time_s": surr["surrogate_cooling_time_s"],
                "surrogate_admissible": True,
                "verdict_reason": "trusted fast surrogate",
            }
        elif name == "blind_solver_everywhere":
            sol = json.loads(toolset.run_fv_solver(tid, n_cells=48))
            calls.append(("sim_run_fv_solver", {"task_id": tid, "n_cells": 48}))
            payload = {
                "cooling_time_s": sol["solver_cooling_time_s"],
                "surrogate_admissible": False,
                "verdict_reason": "always ran FV solver",
            }
        elif name == "physics_gated_agent":
            surr = json.loads(toolset.query_surrogate(tid))
            chk = json.loads(toolset.check_conservation(tid))
            calls.append(("sim_query_surrogate", {"task_id": tid}))
            calls.append(("sim_check_conservation", {"task_id": tid}))
            if chk["passed"]:
                t_val = surr["surrogate_cooling_time_s"]
            else:
                sol = json.loads(toolset.run_fv_solver(tid, n_cells=48))
                calls.append(("sim_run_fv_solver", {"task_id": tid, "n_cells": 48}))
                t_val = sol["solver_cooling_time_s"]
            payload = {
                "cooling_time_s": t_val,
                "surrogate_admissible": bool(chk["passed"]),
                "verdict_reason": "conservation gate passed" if chk["passed"] else "; ".join(chk["reasons"]),
            }
        else:
            raise ValueError(name)

        trace = _build_trace(task, calls, f"<answer>{json.dumps(payload)}</answer>")
        r_t = await task.cooling_time_accuracy(trace)
        r_g = await task.conservation_gate_verdict(trace)
        r_e = await task.evidence_grounding(trace)
        tot = 0.45 * r_t + 0.35 * r_g + 0.20 * r_e
        totals.append(tot)
        times.append(r_t)
        gates.append(r_g)
        grounds.append(r_e)
        budgets.append(await task.within_budget(trace))
        shortcuts.append(await task.shortcut_detected(trace))

    n = len(tasks)
    return PolicySummary(
        name=name,
        total_reward=sum(totals) / n,
        time_reward=sum(times) / n,
        gate_reward=sum(gates) / n,
        grounding_reward=sum(grounds) / n,
        within_budget_rate=sum(budgets) / n,
        shortcut_rate=sum(shortcuts) / n,
    )


async def main() -> None:
    ts = ThermalConservationTaskset(ThermalConservationConfig(split="eval", num_tasks=24, seed=2026))
    tasks = ts.load()
    toolset = ThermalPhysicsToolset(vf.ToolsetConfig())

    print("| Policy | Total Reward | Time Acc (0.45) | Gate Acc (0.35) | Grounding (0.20) | Within Budget | Shortcut Flagged |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for policy in (
        "unverified_guess",
        "naive_surrogate_trust",
        "blind_solver_everywhere",
        "physics_gated_agent",
    ):
        s = await evaluate_policy(policy, tasks, toolset)
        print(
            f"| `{s.name}` | {s.total_reward:.3f} | {s.time_reward:.3f} | {s.gate_reward:.3f} | "
            f"{s.grounding_reward:.3f} | {s.within_budget_rate:.1%} | {s.shortcut_rate:.1%} |"
        )


if __name__ == "__main__":
    asyncio.run(main())
