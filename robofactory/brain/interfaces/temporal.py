"""Temporal Constraint Interface: Validate_Scheduling (VS) & Dynamic Schedule Analysis.

Implements Section 4.2 (Figure 3c), Section 5.3, and Appendix A of the RoboFactory paper:
- Sequential: verifies ordered action dependencies (e.g., Agent_1 finishes opening
  pot lid or moving out of shared zone before Agent_2 enters).
- Simultaneous: verifies synchronized parallel execution (e.g., two arms lifting
  a long barrier or holding a camera simultaneously without desynchronization).
- ChronologicalSharing: verifies temporal-spatial sharing where agents access the
  same 3D region at disjoint time intervals (improving data efficiency & episode length).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .occupancy import DynamicOccupancyModel
from ..schema import (
    AgentTrajectory,
    ConstraintConfig,
    InterfaceCheckResult,
    SceneState,
    TemporalConstraint,
    format_agent_name,
)


def validate_scheduling(
    agent_ids: Sequence[int],
    dependency_type: str,
    scene_state: SceneState,
    trajectories: Dict[int, AgentTrajectory],
    config: ConstraintConfig,
    occupancy_model: Optional[DynamicOccupancyModel] = None,
    sync_height: bool = False,
    call_str: str = "",
) -> InterfaceCheckResult:
    """Validate_Scheduling (VS): verify temporal ordering, sync, or chronological sharing."""
    names = [format_agent_name(a) for a in agent_ids]
    dep = dependency_type.strip()
    if not call_str:
        call_str = f'VS([{", ".join(names)}], "{dep}")'

    if len(agent_ids) < 2:
        return InterfaceCheckResult(
            interface="VS",
            category="Temporal",
            passed=True,
            reason="Fewer than 2 agents specified; temporal scheduling trivially satisfied.",
            call_str=call_str,
        )

    dep_low = dep.lower()

    # ------------------------------------------------------------------
    # 1. Sequential: agent_ids[0] -> agent_ids[1] -> ...
    # ------------------------------------------------------------------
    if dep_low in ("sequential", "sequence", "ordered", "before"):
        # If any downstream agent is intentionally idle in this subgoal step (waiting for a
        # future subgoal step after the upstream agent completes), Sequential is satisfied!
        for i in range(len(agent_ids) - 1):
            a_prev, a_next = agent_ids[i], agent_ids[i + 1]
            t_prev = trajectories.get(a_prev)
            t_next = trajectories.get(a_next)
            if t_next is None or t_next.is_idle:
                continue
            if t_prev is None or t_prev.is_idle:
                # Previous agent didn't move in this subgoal (already finished in prior step)
                continue
            if t_next.start_step < t_prev.end_step:
                return InterfaceCheckResult(
                    interface="VS",
                    category="Temporal",
                    passed=False,
                    reason=(
                        f"Sequential order violated: {format_agent_name(a_next)} starts at "
                        f"step {t_next.start_step} before {format_agent_name(a_prev)} finishes "
                        f"at step {t_prev.end_step}. Place {format_agent_name(a_next)} in a "
                        f"later phase (phase > {format_agent_name(a_prev)}'s phase)."
                    ),
                    call_str=call_str,
                    details={
                        "dependency": "Sequential",
                        "prev_agent": a_prev,
                        "next_agent": a_next,
                        "prev_end_step": t_prev.end_step,
                        "next_start_step": t_next.start_step,
                    },
                )
        return InterfaceCheckResult(
            interface="VS",
            category="Temporal",
            passed=True,
            reason=f"Sequential execution order verified for {names}.",
            call_str=call_str,
        )

    # ------------------------------------------------------------------
    # 2. Simultaneous: all agents in agent_ids move together in sync
    # ------------------------------------------------------------------
    if dep_low in ("simultaneous", "parallel", "synchronized", "sync"):
        missing = [a for a in agent_ids if a not in trajectories or trajectories[a].is_idle]
        if missing:
            return InterfaceCheckResult(
                interface="VS",
                category="Temporal",
                passed=False,
                reason=(
                    f"Synchronization failure: {[format_agent_name(a) for a in missing]} "
                    f"is idle/missing while expected to execute simultaneously with {names}. "
                    f"Assign all agents in {names} to the same execution phase."
                ),
                call_str=call_str,
                details={"dependency": "Simultaneous", "missing_or_idle": missing},
            )

        starts = [trajectories[a].start_step for a in agent_ids]
        ends = [trajectories[a].end_step for a in agent_ids]
        durations = [max(1, trajectories[a].num_steps) for a in agent_ids]

        start_spread = max(starts) - min(starts)
        if start_spread > config.sync_start_tolerance:
            return InterfaceCheckResult(
                interface="VS",
                category="Temporal",
                passed=False,
                reason=(
                    f"Desynchronized start times for {names}: start steps={starts} "
                    f"(spread={start_spread} > tol={config.sync_start_tolerance}). "
                    f"Place {names} in the exact same phase so they move simultaneously."
                ),
                call_str=call_str,
                details={"starts": starts, "start_spread": start_spread},
            )

        # Verify temporal overlap exists
        overlap_start = max(starts)
        overlap_end = min(ends)
        if overlap_end <= overlap_start:
            return InterfaceCheckResult(
                interface="VS",
                category="Temporal",
                passed=False,
                reason=(
                    f"Agents {names} do not overlap in time "
                    f"(intervals={list(zip(starts, ends))})."
                ),
                call_str=call_str,
                details={"intervals": list(zip(starts, ends))},
            )

        # If height synchronization is required (e.g. lifting barrier / camera jointly)
        if sync_height:
            max_dz = 0.0
            worst_t = overlap_start
            for t in range(overlap_start, overlap_end, max(1, config.check_step_stride)):
                zs = [float(trajectories[a].pose_at_global_step(t)[2]) for a in agent_ids]
                dz = max(zs) - min(zs)
                if dz > max_dz:
                    max_dz = dz
                    worst_t = t
            if max_dz > config.sync_height_tolerance:
                return InterfaceCheckResult(
                    interface="VS",
                    category="Temporal",
                    passed=False,
                    reason=(
                        f"Synchronized lift desynchronization among {names}: vertical height "
                        f"delta_z={max_dz:.3f}m > tol={config.sync_height_tolerance:.3f}m at step {worst_t}."
                    ),
                    call_str=call_str,
                    details={"max_delta_z_m": round(max_dz, 4), "worst_step": worst_t},
                )

        return InterfaceCheckResult(
            interface="VS",
            category="Temporal",
            passed=True,
            reason=(
                f"Simultaneous execution verified for {names} "
                f"(starts={starts}, durations={durations})."
            ),
            call_str=call_str,
            details={"starts": starts, "durations": durations},
        )

    # ------------------------------------------------------------------
    # 3. ChronologicalSharing: shared spatial voxels accessed at disjoint times
    # ------------------------------------------------------------------
    if dep_low in ("chronologicalsharing", "chronological", "time_sharing", "temporal_sharing"):
        if occupancy_model is None:
            occupancy_model = DynamicOccupancyModel.from_trajectories(
                scene_state=scene_state,
                trajectories=trajectories,
                voxel_size=config.voxel_size,
                workspace_min=config.workspace_min,
                workspace_max=config.workspace_max,
                link_spacing=config.link_sample_spacing,
                step_stride=config.check_step_stride,
            )

        buf = config.temporal_buffer_steps
        for i in range(len(agent_ids)):
            for j in range(i + 1, len(agent_ids)):
                a, b = agent_ids[i], agent_ids[j]
                shared, times_a, times_b = occupancy_model.shared_zone_intervals(a, b)
                if not shared:
                    continue
                # Check if any occupied times are within temporal buffer
                min_gap = min(abs(ta - tb) for ta in times_a for tb in times_b)
                if min_gap < buf:
                    return InterfaceCheckResult(
                        interface="VS",
                        category="Temporal",
                        passed=False,
                        reason=(
                            f"Chronological space-sharing conflict between {format_agent_name(a)} "
                            f"and {format_agent_name(b)}: both occupy {len(shared)} shared voxel(s) "
                            f"with minimum time gap {min_gap} steps < buffer {buf} steps "
                            f"({format_agent_name(a)} steps [{min(times_a)}..{max(times_a)}], "
                            f"{format_agent_name(b)} steps [{min(times_b)}..{max(times_b)}]). "
                            f"Separate them into sequential phases or have the first agent retreat."
                        ),
                        call_str=call_str,
                        details={
                            "agents": [a, b],
                            "shared_voxel_count": len(shared),
                            "min_time_gap": min_gap,
                            "buffer_steps": buf,
                        },
                    )
        return InterfaceCheckResult(
            interface="VS",
            category="Temporal",
            passed=True,
            reason=f"Chronological space-sharing verified cleanly for {names}.",
            call_str=call_str,
        )

    return InterfaceCheckResult(
        interface="VS",
        category="Temporal",
        passed=False,
        reason=f"Unknown temporal dependency type '{dependency_type}'. Expected Sequential, Simultaneous, or ChronologicalSharing.",
        call_str=call_str,
    )


def compute_scheduled_phases(
    agent_ids: Sequence[int],
    temporal_constraints: Sequence[TemporalConstraint],
) -> List[List[int]]:
    """Compute a minimal-length valid phase schedule (DAG topological layering)
    respecting Sequential and Simultaneous temporal constraints.

    Agents with no ordering conflict are grouped into the earliest possible phase
    so they execute in parallel (minimizing episode length as in Table 5 of the paper).
    """
    unique_agents = sorted(set(agent_ids))
    if not unique_agents:
        return []

    # Union-Find for Simultaneous groups
    parent = {a: a for a in unique_agents}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for tc in temporal_constraints:
        if tc.dependency_type.lower() in ("simultaneous", "parallel", "synchronized", "sync"):
            valid = [a for a in tc.agents if a in parent]
            for k in range(len(valid) - 1):
                union(valid[k], valid[k + 1])

    # Build DAG on supernodes
    groups: Dict[int, List[int]] = {}
    for a in unique_agents:
        groups.setdefault(find(a), []).append(a)

    edges: Dict[int, set] = {g: set() for g in groups}
    indegree: Dict[int, int] = {g: 0 for g in groups}
    for tc in temporal_constraints:
        if tc.dependency_type.lower() in ("sequential", "sequence", "ordered", "before"):
            valid = [a for a in tc.agents if a in parent]
            for k in range(len(valid) - 1):
                u, v = find(valid[k]), find(valid[k + 1])
                if u != v and v not in edges[u]:
                    edges[u].add(v)
                    indegree[v] += 1

    # Kahn's layered topological sort -> maximizes parallelism
    phases: List[List[int]] = []
    ready = sorted([g for g, deg in indegree.items() if deg == 0])
    visited = set()
    while ready:
        layer_agents: List[int] = []
        next_ready: List[int] = []
        for g in ready:
            visited.add(g)
            layer_agents.extend(sorted(groups[g]))
            for nxt in sorted(edges[g]):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    next_ready.append(nxt)
        phases.append(sorted(layer_agents))
        ready = sorted(next_ready)

    # Cycle fallback: append any remaining nodes sequentially
    for g in sorted(groups.keys()):
        if g not in visited:
            phases.append(sorted(groups[g]))

    return phases
