"""Spatial Constraint Interface: Validate_Spatial_Occupancy (VSO).

Implements Section 4.2 (Figure 3b) of the RoboFactory paper:
- Uses 5cm x 5cm x 5cm 3D voxel occupancy grids built from robot joint/link
  forward kinematics and scene object / depth representations.
- Detects agent-agent collisions, agent-obstacle collisions (while exempting
  the specific target object an agent is intentionally grasping), and restricted
  workspace zone violations.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .occupancy import DynamicOccupancyModel, VoxelOccupancyGrid
from ..schema import (
    AgentTrajectory,
    ConstraintConfig,
    InterfaceCheckResult,
    SceneState,
    format_agent_name,
)


def validate_spatial_occupancy(
    agent_ids: Sequence[int],
    scene_state: SceneState,
    trajectories: Dict[int, AgentTrajectory],
    config: ConstraintConfig,
    occupancy_model: Optional[DynamicOccupancyModel] = None,
    avoid_agents: Optional[Sequence[int]] = None,
    avoid_objects: Optional[Sequence[str]] = None,
    restricted_zone: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
    call_str: str = "",
) -> InterfaceCheckResult:
    """Validate_Spatial_Occupancy (VSO): check 3D voxel collisions for ``agent_ids``."""
    names = [format_agent_name(a) for a in agent_ids]
    if not call_str:
        call_str = f"VSO({names[0]})" if len(names) == 1 else f"VSO([{', '.join(names)}])"

    if occupancy_model is None:
        occupancy_model = DynamicOccupancyModel.from_trajectories(
            scene_state=scene_state,
            trajectories=trajectories,
            voxel_size=config.voxel_size,
            workspace_min=config.workspace_min,
            workspace_max=config.workspace_max,
            link_spacing=config.link_sample_spacing,
            dilation_voxels=int(config.collision_margin),
            step_stride=config.check_step_stride,
        )

    all_agent_ids = sorted(scene_state.agents.keys())
    violations: List[str] = []
    details_events: List[Dict] = []

    # 1. Agent-Agent 3D voxel collision check
    checked_pairs = set()
    for aid in agent_ids:
        others = list(avoid_agents) if avoid_agents is not None else [o for o in all_agent_ids if o != aid]
        for other_id in others:
            if other_id == aid or other_id not in scene_state.agents:
                continue
            pair = (min(aid, other_id), max(aid, other_id))
            if pair in checked_pairs:
                continue
            checked_pairs.add(pair)
            events = occupancy_model.detect_agent_pair_collisions(aid, other_id)
            if events:
                first = events[0]
                pos_str = np.round(first.world_center, 3).tolist()
                violations.append(
                    f"Collision between {first.entity_a} and {first.entity_b} "
                    f"at step {first.timestep} (world pos ~ {pos_str}, "
                    f"{len(first.voxels)} overlapping 5cm voxel(s); total {len(events)} colliding steps)."
                )
                details_events.append(
                    {
                        "type": "agent_collision",
                        "agents": [aid, other_id],
                        "first_step": first.timestep,
                        "num_colliding_steps": len(events),
                        "world_pos": pos_str,
                    }
                )

    # 2. Explicit obstacle / non-target object collision check
    if avoid_objects:
        for aid in agent_ids:
            traj = trajectories.get(aid)
            target_obj = traj.target_object if traj is not None else None
            for obj_name in avoid_objects:
                if obj_name == target_obj:
                    continue
                obj_voxels = occupancy_model.static_obstacles.get(obj_name)
                if not obj_voxels:
                    continue
                for t in occupancy_model.timesteps:
                    inter = occupancy_model.occupancy[t].get(aid, set()) & obj_voxels
                    if inter:
                        c = np.mean(
                            [occupancy_model.grid.voxel_to_world(v) for v in inter], axis=0
                        )
                        pos_str = np.round(c, 3).tolist()
                        violations.append(
                            f"{format_agent_name(aid)} collides with obstacle '{obj_name}' "
                            f"at step {t} (world pos ~ {pos_str})."
                        )
                        details_events.append(
                            {
                                "type": "object_collision",
                                "agent": aid,
                                "object": obj_name,
                                "first_step": t,
                                "world_pos": pos_str,
                            }
                        )
                        break

    # 3. Restricted zone check
    if restricted_zone is not None:
        zmin = np.asarray(restricted_zone[0], dtype=np.float64)
        zmax = np.asarray(restricted_zone[1], dtype=np.float64)
        center = 0.5 * (zmin + zmax)
        half_ext = 0.5 * np.maximum(zmax - zmin, 1e-4)
        tmp = VoxelOccupancyGrid(
            config.voxel_size, config.workspace_min, config.workspace_max
        )
        zone_voxels = tmp.add_box(center, half_ext, label="restricted_zone")
        for aid in agent_ids:
            for t in occupancy_model.timesteps:
                inter = occupancy_model.occupancy[t].get(aid, set()) & zone_voxels
                if inter:
                    c = np.mean(
                        [occupancy_model.grid.voxel_to_world(v) for v in inter], axis=0
                    )
                    pos_str = np.round(c, 3).tolist()
                    violations.append(
                        f"{format_agent_name(aid)} enters restricted zone at step {t} "
                        f"(world pos ~ {pos_str})."
                    )
                    details_events.append(
                        {
                            "type": "restricted_zone",
                            "agent": aid,
                            "first_step": t,
                            "world_pos": pos_str,
                        }
                    )
                    break

    if not violations:
        return InterfaceCheckResult(
            interface="VSO",
            category="Spatial",
            passed=True,
            reason=(
                f"No 3D spatial occupancy collisions detected for {names} across "
                f"{len(occupancy_model.timesteps)} sampled steps "
                f"(voxel_size={config.voxel_size:.2f}m)."
            ),
            call_str=call_str,
            details={"voxel_size_m": config.voxel_size, "checked_steps": len(occupancy_model.timesteps)},
        )

    return InterfaceCheckResult(
        interface="VSO",
        category="Spatial",
        passed=False,
        reason=(
            " ".join(violations)
            + " Re-schedule overlapping agents into sequential phases or add a safe retreat/clearance offset."
        ),
        call_str=call_str,
        details={"events": details_events},
    )
