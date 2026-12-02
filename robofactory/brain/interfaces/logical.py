"""Logical Constraint Interfaces: Validate_Interaction (VI), Validate_Direction (VD),
and multi-agent Height Consistency (VHC).

Implements Section 4.2 (Figure 3a) and Appendix A of the RoboFactory paper:
- Interaction Position (VI): checks whether an agent interacts with an object at
  the designated annotated contact point (from ``model_data.json``) rather than
  an invalid region (e.g., grasping a camera lens instead of its handle).
- Interaction Direction (VD): checks whether the agent's gripper orientation
  satisfies the required geometric relationship (perpendicular, parallel,
  top_down, horizontal, aligned) with the object / annotated contact normal.
- Height Consistency (VHC): checks multi-agent logical coordination rules such as
  maintaining equal gripper height when jointly carrying a barrier or camera.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .kinematics import (
    angle_between_vectors_deg,
    compute_world_contact_pose,
    compute_world_target_pose,
    quat_to_mat,
)
from ..schema import (
    AgentTrajectory,
    ConstraintConfig,
    InterfaceCheckResult,
    ObjectState,
    SceneState,
    format_agent_name,
)


def resolve_contact_point_id(
    obj: ObjectState,
    contact_point: Union[int, str, None],
) -> Tuple[Optional[int], str]:
    """Map a semantic contact label (e.g. ``"handle1"``, ``"shutter"``, ``"left"``)
    or integer ID onto an index in ``obj.annotation['contact_points_pose']``.

    Returns ``(contact_id, resolved_label)``. ``contact_id`` is ``None`` if the
    object has no annotated contact points.
    """
    ann = obj.annotation
    if not ann or not ann.get("contact_points_pose"):
        return None, str(contact_point or "center")

    n_contacts = len(ann["contact_points_pose"])
    descriptions: List[str] = (
        ann.get("contact_points_discription")
        or ann.get("contact_points_description")
        or []
    )
    labels_map: Dict[str, int] = ann.get("contact_point_labels", {})

    if contact_point is None:
        return 0, descriptions[0] if descriptions else "contact_0"

    if isinstance(contact_point, (int, np.integer)):
        idx = int(contact_point)
        if 0 <= idx < n_contacts:
            desc = descriptions[idx] if idx < len(descriptions) else f"contact_{idx}"
            return idx, desc
        return None, f"invalid_id_{idx}"

    label = str(contact_point).strip().lower()

    # 1. Explicit semantic label dictionary in annotation (modern extension)
    for k, v in labels_map.items():
        if k.lower() == label and 0 <= int(v) < n_contacts:
            return int(v), k

    # 2. Pure integer string
    if label.isdigit():
        idx = int(label)
        if 0 <= idx < n_contacts:
            return idx, descriptions[idx] if idx < len(descriptions) else f"contact_{idx}"

    # 3. Direct substring / keyword match against contact_points_discription
    label_tokens = set(re.findall(r"[a-z0-9]+", label))
    best_idx, best_score = None, 0
    for idx, desc in enumerate(descriptions):
        dlow = desc.lower()
        if label in dlow:
            return idx, desc
        tokens = set(re.findall(r"[a-z0-9]+", dlow))
        score = len(label_tokens & tokens)
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx is not None and best_score > 0:
        return best_idx, descriptions[best_idx]

    # 4. RoboFactory task-specific conventions (matches planner/solutions/*.py)
    obj_low = obj.name.lower()
    if "camera" in obj_low:
        if any(k in label for k in ("shutter", "button", "press", "top")):
            return min(2, n_contacts - 1), "shutter"
        if any(k in label for k in ("handle2", "right", "side2")):
            return min(0, n_contacts - 1), "handle2"
        if any(k in label for k in ("handle1", "left", "side1", "handle")):
            return min(1, n_contacts - 1), "handle1"
    if "barrier" in obj_low:
        if any(k in label for k in ("end2", "right", "point2", "2")):
            return min(2, n_contacts - 1), "barrier_end2"
        if any(k in label for k in ("end1", "left", "point1", "1")):
            return min(1, n_contacts - 1), "barrier_end1"
    if "pot" in obj_low and any(k in label for k in ("lid", "handle", "top", "cover")):
        return min(3, n_contacts - 1), "pot_lid"
    if "shoe" in obj_low:
        if any(k in label for k in ("front", "toe", "2", "right")):
            return min(0, n_contacts - 1), "shoe_point0"
        if any(k in label for k in ("heel", "back", "1", "left")):
            return min(1, n_contacts - 1), "shoe_point1"

    # Generic numbered suffix (e.g., "point1" -> 0, "point2" -> 1)
    m = re.search(r"(\d+)$", label)
    if m:
        num = int(m.group(1))
        if 0 <= num < n_contacts:
            return num, f"contact_{num}"
        if 1 <= num <= n_contacts:
            return num - 1, f"contact_{num - 1}"

    # Fallback: default to contact 0 if object has annotations
    return 0, descriptions[0] if descriptions else "contact_0"


def validate_interaction(
    agent_id: int,
    target_object: str,
    contact_point: Union[int, str, None],
    scene_state: SceneState,
    trajectories: Dict[int, AgentTrajectory],
    config: ConstraintConfig,
    call_str: str = "",
) -> InterfaceCheckResult:
    """Validate_Interaction (VI): verify agent's trajectory reaches designated contact point."""
    agent_name = format_agent_name(agent_id)
    if not call_str:
        cp_repr = f'"{contact_point}"' if isinstance(contact_point, str) else str(contact_point)
        call_str = f'VI({agent_name}, "{target_object}", {cp_repr})'

    traj = trajectories.get(agent_id)
    if traj is None or traj.num_steps == 0:
        return InterfaceCheckResult(
            interface="VI",
            category="Logical",
            passed=False,
            reason=f"{agent_name} has no planned trajectory to interact with '{target_object}'.",
            call_str=call_str,
        )

    obj = scene_state.objects.get(target_object)
    if obj is None:
        # Try case-insensitive match
        for k, v in scene_state.objects.items():
            if k.lower() == target_object.lower():
                obj = v
                break
    if obj is None:
        return InterfaceCheckResult(
            interface="VI",
            category="Logical",
            passed=False,
            reason=f"Target object '{target_object}' not found in scene objects {list(scene_state.objects.keys())}.",
            call_str=call_str,
        )

    contact_id, resolved_label = resolve_contact_point_id(obj, contact_point)

    # Determine expected world-frame interaction position
    if contact_id is not None and obj.annotation and obj.annotation.get("contact_points_pose"):
        if str(contact_point).lower() in ("target", "inside", "center_target") and obj.annotation.get("target_pose"):
            expected_pose = compute_world_target_pose(obj.pose, obj.annotation, target_id=0)
        else:
            expected_pose = compute_world_contact_pose(obj.pose, obj.annotation, contact_id=contact_id)
        expected_pos = expected_pose[:3]
    else:
        # Unannotated primitive (e.g., cubeA, goal_region): use object center / top surface
        expected_pos = obj.pose[:3].copy()

    # Determine interaction evaluation poses:
    # - If the gripper transitions open->closed during this trajectory (grasp + lift),
    #   evaluate at the grasp moment (when gripper closes).
    # - Otherwise, evaluate at the final target pose of the trajectory so fly-by paths
    #   that pass near the contact point on their way to a wrong target are properly rejected.
    tcp_positions = traj.tcp_poses[:, :3]
    eval_indices = [len(tcp_positions) - 1]
    if traj.gripper_seq is not None and len(traj.gripper_seq) == len(tcp_positions):
        g = traj.gripper_seq
        # Detect open->closed transitions (grasp) or closed->open (place/release)
        for k in range(1, len(g)):
            if (g[k - 1] >= 0.0 and g[k] < 0.0) or (g[k - 1] < 0.0 and g[k] >= 0.0):
                eval_indices.append(k)
    # Also include the pose right before a final short press/retract if action is move_relative
    if traj.action_type == "move_relative" and len(tcp_positions) >= 2:
        eval_indices.append(0)
        eval_indices.extend(range(len(tcp_positions)))

    eval_pts = tcp_positions[sorted(set(eval_indices))]
    dists = np.linalg.norm(eval_pts - expected_pos[None, :], axis=1)
    best_local = int(np.argmin(dists))
    min_idx = sorted(set(eval_indices))[best_local]
    min_dist = float(dists[best_local])
    final_dist = float(np.linalg.norm(tcp_positions[-1] - expected_pos))

    # Tolerance scales slightly for larger unannotated primitives
    tol = config.contact_pos_tolerance
    if contact_id is None:
        tol = max(tol, float(np.linalg.norm(obj.half_extents)) + 0.03)

    if min_dist <= tol:
        return InterfaceCheckResult(
            interface="VI",
            category="Logical",
            passed=True,
            reason=(
                f"{agent_name} validly reaches '{target_object}' contact '{resolved_label}' "
                f"(min_dist={min_dist:.3f}m <= {tol:.3f}m at local step {min_idx})."
            ),
            call_str=call_str,
            details={
                "agent_id": agent_id,
                "object": obj.name,
                "contact_id": contact_id,
                "resolved_label": resolved_label,
                "expected_pos": np.round(expected_pos, 4).tolist(),
                "closest_tcp_pos": np.round(tcp_positions[min_idx], 4).tolist(),
                "min_dist_m": round(min_dist, 4),
                "final_dist_m": round(final_dist, 4),
                "tolerance_m": tol,
            },
        )

    return InterfaceCheckResult(
        interface="VI",
        category="Logical",
        passed=False,
        reason=(
            f"Contact point mismatch for {agent_name} on '{obj.name}' "
            f"(expected contact '{resolved_label}' [id={contact_id}] at "
            f"{np.round(expected_pos, 3).tolist()}, closest TCP was "
            f"{np.round(tcp_positions[min_idx], 3).tolist()}, dist={min_dist:.3f}m > tol={tol:.3f}m). "
            f"Adjust target contact_id or grasp pose to match the designated contact point."
        ),
        call_str=call_str,
        details={
            "agent_id": agent_id,
            "object": obj.name,
            "contact_id": contact_id,
            "expected_pos": np.round(expected_pos, 4).tolist(),
            "closest_tcp_pos": np.round(tcp_positions[min_idx], 4).tolist(),
            "min_dist_m": round(min_dist, 4),
            "tolerance_m": tol,
        },
    )


def validate_direction(
    agent_id: int,
    target_object: str,
    required_orientation: str,
    scene_state: SceneState,
    trajectories: Dict[int, AgentTrajectory],
    config: ConstraintConfig,
    contact_point: Union[int, str, None] = None,
    call_str: str = "",
) -> InterfaceCheckResult:
    """Validate_Direction (VD): verify agent gripper orientation adheres to logical direction."""
    agent_name = format_agent_name(agent_id)
    if not call_str:
        call_str = f'VD({agent_name}, "{target_object}", "{required_orientation}")'

    traj = trajectories.get(agent_id)
    if traj is None or traj.num_steps == 0:
        return InterfaceCheckResult(
            interface="VD",
            category="Logical",
            passed=False,
            reason=f"{agent_name} has no trajectory to validate orientation against '{target_object}'.",
            call_str=call_str,
        )

    obj = scene_state.objects.get(target_object)
    if obj is None:
        for k, v in scene_state.objects.items():
            if k.lower() == target_object.lower():
                obj = v
                break
    if obj is None:
        return InterfaceCheckResult(
            interface="VD",
            category="Logical",
            passed=False,
            reason=f"Target object '{target_object}' not found in scene.",
            call_str=call_str,
        )

    # Evaluate gripper pose at closest point to object (or final pose)
    dists = np.linalg.norm(traj.tcp_poses[:, :3] - obj.pose[None, :3], axis=1)
    eval_idx = int(np.argmin(dists))
    tcp_pose = traj.tcp_poses[eval_idx]
    R_tcp = quat_to_mat(tcp_pose[3:7])
    # In Panda TCP frame, local +Z is the gripper approach axis (pointing from wrist toward fingertips)
    gripper_approach_z = R_tcp[:, 2]
    # In RoboFactory labeled contact poses (after convert_matrix), local +X is pre_dis retreat axis
    gripper_x = R_tcp[:, 0]

    req = (required_orientation or "aligned").strip().lower()
    tol_deg = config.direction_angle_tolerance_deg

    # Resolve annotated reference orientation if available
    ref_contact_id = contact_point if contact_point is not None else traj.target_contact
    cid, _ = resolve_contact_point_id(obj, ref_contact_id)
    annotated_pose = None
    if cid is not None and obj.annotation and obj.annotation.get("contact_points_pose"):
        annotated_pose = compute_world_contact_pose(obj.pose, obj.annotation, contact_id=cid)

    if req in ("aligned", "annotated", "match_contact") and annotated_pose is not None:
        R_exp = quat_to_mat(annotated_pose[3:7])
        # Compare approach axis (+Z) and pre-approach axis (+X)
        angle_z = angle_between_vectors_deg(R_tcp[:, 2], R_exp[:, 2])
        angle_x = angle_between_vectors_deg(R_tcp[:, 0], R_exp[:, 0])
        err_deg = min(angle_z, angle_x)
        desc_axis = "annotated contact frame"
    elif req in ("top_down", "downward", "vertical"):
        err_deg = angle_between_vectors_deg(gripper_approach_z, np.array([0.0, 0.0, -1.0]))
        desc_axis = "world -Z (top-down)"
    elif req in ("perpendicular", "orthogonal", "normal"):
        # If object has annotated contact pose, compare against annotated approach axis;
        # otherwise compare gripper approach axis against the object's top/table normal (-Z).
        if annotated_pose is not None:
            R_exp = quat_to_mat(annotated_pose[3:7])
            # Allow matching either the annotated contact approach direction or world -Z
            angle_ann_z = angle_between_vectors_deg(gripper_approach_z, R_exp[:, 2])
            angle_ann_x = angle_between_vectors_deg(gripper_x, R_exp[:, 0])
            angle_down = angle_between_vectors_deg(gripper_approach_z, np.array([0.0, 0.0, -1.0]))
            err_deg = min(angle_ann_z, angle_ann_x, angle_down)
            desc_axis = f"perpendicular surface/annotated axis of '{obj.name}'"
        else:
            obj_up = quat_to_mat(obj.pose[3:7])[:, 2]
            err_deg = min(
                angle_between_vectors_deg(gripper_approach_z, -obj_up),
                angle_between_vectors_deg(gripper_approach_z, np.array([0.0, 0.0, -1.0])),
            )
            desc_axis = f"normal of '{obj.name}'"
    elif req in ("horizontal", "side", "lateral"):
        # Gripper approach axis should lie near the XY horizontal plane (|z| ~ 0)
        z_angle = angle_between_vectors_deg(gripper_approach_z, np.array([0.0, 0.0, 1.0]))
        err_deg = abs(90.0 - z_angle)
        desc_axis = "horizontal XY plane"
    elif req in ("parallel",):
        # Gripper approach axis parallel to object's principal axis or annotated axis
        if annotated_pose is not None:
            R_exp = quat_to_mat(annotated_pose[3:7])
            a1 = angle_between_vectors_deg(gripper_approach_z, R_exp[:, 2])
            err_deg = min(a1, abs(180.0 - a1))
        else:
            obj_x = quat_to_mat(obj.pose[3:7])[:, 0]
            a1 = angle_between_vectors_deg(gripper_approach_z, obj_x)
            err_deg = min(a1, abs(180.0 - a1))
        desc_axis = f"parallel axis of '{obj.name}'"
    else:
        # Unknown direction string -> fall back to annotated frame if present, else top-down
        if annotated_pose is not None:
            R_exp = quat_to_mat(annotated_pose[3:7])
            err_deg = min(
                angle_between_vectors_deg(gripper_approach_z, R_exp[:, 2]),
                angle_between_vectors_deg(gripper_x, R_exp[:, 0]),
            )
        else:
            err_deg = angle_between_vectors_deg(gripper_approach_z, np.array([0.0, 0.0, -1.0]))
        desc_axis = f"required orientation '{req}'"

    passed = err_deg <= tol_deg
    if passed:
        return InterfaceCheckResult(
            interface="VD",
            category="Logical",
            passed=True,
            reason=(
                f"{agent_name} gripper direction satisfies '{required_orientation}' w.r.t. "
                f"{desc_axis} (error={err_deg:.1f} deg <= {tol_deg:.1f} deg)."
            ),
            call_str=call_str,
            details={"angle_error_deg": round(err_deg, 2), "tolerance_deg": tol_deg},
        )

    return InterfaceCheckResult(
        interface="VD",
        category="Logical",
        passed=False,
        reason=(
            f"Gripper orientation violation for {agent_name} on '{obj.name}': "
            f"expected '{required_orientation}' ({desc_axis}), got angular error "
            f"{err_deg:.1f} deg > tolerance {tol_deg:.1f} deg. "
            f"Use annotated contact pose orientation or re-orient gripper."
        ),
        call_str=call_str,
        details={"angle_error_deg": round(err_deg, 2), "tolerance_deg": tol_deg},
    )


def validate_height_consistency(
    agent_ids: Sequence[int],
    trajectories: Dict[int, AgentTrajectory],
    config: ConstraintConfig,
    call_str: str = "",
) -> InterfaceCheckResult:
    """Validate_Height_Consistency (VHC): verify collaborating agents keep equal gripper Z."""
    names = [format_agent_name(a) for a in agent_ids]
    if not call_str:
        call_str = f"VHC([{', '.join(names)}])"

    if len(agent_ids) < 2:
        return InterfaceCheckResult(
            interface="VHC",
            category="Logical",
            passed=True,
            reason="Fewer than 2 agents specified; height consistency trivially satisfied.",
            call_str=call_str,
        )

    missing = [a for a in agent_ids if a not in trajectories or trajectories[a].num_steps == 0]
    if missing:
        return InterfaceCheckResult(
            interface="VHC",
            category="Logical",
            passed=False,
            reason=f"Missing trajectories for height consistency check: {[format_agent_name(a) for a in missing]}.",
            call_str=call_str,
        )

    t_start = min(trajectories[a].start_step for a in agent_ids)
    t_end = max(trajectories[a].end_step for a in agent_ids)
    max_diff = 0.0
    worst_t = t_start
    tol = config.height_consistency_tolerance

    for t in range(t_start, t_end, max(1, config.check_step_stride)):
        zs = [float(trajectories[a].pose_at_global_step(t)[2]) for a in agent_ids]
        diff = max(zs) - min(zs)
        if diff > max_diff:
            max_diff = diff
            worst_t = t

    if max_diff <= tol:
        return InterfaceCheckResult(
            interface="VHC",
            category="Logical",
            passed=True,
            reason=f"Agents {names} maintain consistent gripper height (max delta_z={max_diff:.3f}m <= {tol:.3f}m).",
            call_str=call_str,
            details={"max_delta_z_m": round(max_diff, 4), "tolerance_m": tol},
        )

    return InterfaceCheckResult(
        interface="VHC",
        category="Logical",
        passed=False,
        reason=(
            f"Gripper height inconsistency among {names}: max vertical mismatch "
            f"delta_z={max_diff:.3f}m > tolerance {tol:.3f}m at global step {worst_t}. "
            f"Synchronize start steps, lift heights, and trajectory durations."
        ),
        call_str=call_str,
        details={"max_delta_z_m": round(max_diff, 4), "worst_step": worst_t, "tolerance_m": tol},
    )
