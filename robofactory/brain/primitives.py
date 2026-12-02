"""Motion Primitives layer bridging RoboBrain subgoals to RoboFactory motion planners.

Implements Appendix A ("Trajectory Generation") of the RoboFactory paper:
- Exposes high-level motion primitives (MOVE_TO_CONTACT, MOVE_TO_TARGET,
  MOVE_TO_GRASP_OBB, MOVE_FOR_STACK, MOVE_RELATIVE, MOVE_TO_POSE,
  OPEN_GRIPPER, CLOSE_GRIPPER, WAIT).
- Generates **dry-run candidate trajectories** ``MultiAgentTrajectory`` so
  RoboChecker can validate them BEFORE executing in the simulator.
- Works seamlessly with BOTH a live ManiSkill ``PandaArmMotionPlanningSolver``
  and the standalone kinematic simulator (no SAPIEN required for offline tests).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .interfaces.kinematics import (
    approximate_arm_skeleton_from_tcp,
    compute_world_contact_pose,
    compute_world_target_pose,
    mat_to_quat,
    panda_forward_kinematics,
    quat_to_mat,
)
from .interfaces.logical import resolve_contact_point_id
from .schema import (
    AgentState,
    AgentSubgoal,
    AgentTrajectory,
    MultiAgentTrajectory,
    ObjectState,
    PrimitiveAction,
    SceneState,
    SubgoalPlan,
)


def _slerp_quat(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two ``[qw, qx, qy, qz]`` quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(1e-12, float(np.linalg.norm(a)))
    b = b / max(1e-12, float(np.linalg.norm(b)))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + alpha * (b - a)
        return out / max(1e-12, float(np.linalg.norm(out)))
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_t0 = np.sin(theta0)
    s0 = np.sin((1.0 - alpha) * theta0) / sin_t0
    s1 = np.sin(alpha * theta0) / sin_t0
    return s0 * a + s1 * b


def _interpolate_tcp_poses(start_pose: np.ndarray, end_pose: np.ndarray, n_steps: int) -> np.ndarray:
    """Interpolate ``n_steps`` 7D poses smoothly from ``start_pose`` to ``end_pose``."""
    n_steps = max(2, int(n_steps))
    alphas = np.linspace(0.0, 1.0, n_steps)
    poses = np.zeros((n_steps, 7), dtype=np.float64)
    for i, a in enumerate(alphas):
        poses[i, :3] = (1.0 - a) * start_pose[:3] + a * end_pose[:3]
        poses[i, 3:7] = _slerp_quat(start_pose[3:7], end_pose[3:7], float(a))
    return poses


def _extract_pose7d(obj_or_pose: Any) -> np.ndarray:
    """Extract a 7D ``[x, y, z, qw, qx, qy, qz]`` numpy array from a SAPIEN/ManiSkill Pose or array."""
    if isinstance(obj_or_pose, np.ndarray):
        return np.asarray(obj_or_pose, dtype=np.float64).reshape(-1)[:7]
    if hasattr(obj_or_pose, "raw_pose"):
        raw = obj_or_pose.raw_pose
        if hasattr(raw, "cpu"):
            raw = raw.cpu().numpy()
        return np.asarray(raw, dtype=np.float64).reshape(-1)[:7]
    if hasattr(obj_or_pose, "p") and hasattr(obj_or_pose, "q"):
        p = obj_or_pose.p
        q = obj_or_pose.q
        if hasattr(p, "cpu"):
            p = p.cpu().numpy()
        if hasattr(q, "cpu"):
            q = q.cpu().numpy()
        return np.concatenate([np.asarray(p).reshape(-1)[:3], np.asarray(q).reshape(-1)[:4]]).astype(np.float64)
    return np.asarray(obj_or_pose, dtype=np.float64).reshape(-1)[:7]


def extract_scene_state_from_env(
    env: Any,
    task_instruction: str = "",
    obs: Optional[Dict[str, Any]] = None,
) -> SceneState:
    """Build a ``SceneState`` snapshot from either a live ManiSkill RoboFactory env or MockRoboFactoryEnv."""
    if hasattr(env, "get_scene_state"):
        return env.get_scene_state(task_instruction=task_instruction)

    base_env = getattr(env, "unwrapped", env)
    task_name = getattr(base_env, "cfg", {}).get("task_name", base_env.__class__.__name__)

    # 1. Agents
    agents_dict: Dict[int, AgentState] = {}
    if hasattr(base_env.agent, "agents"):
        raw_agents = list(base_env.agent.agents)
    else:
        raw_agents = [base_env.agent]

    for idx, ag in enumerate(raw_agents):
        base_pose = _extract_pose7d(ag.robot.pose)
        qpos_raw = ag.robot.get_qpos()
        if hasattr(qpos_raw, "cpu"):
            qpos_raw = qpos_raw.cpu().numpy()
        qpos = np.asarray(qpos_raw, dtype=np.float64).reshape(-1)
        tcp_pose = _extract_pose7d(ag.tcp.pose)
        gripper_open = bool(qpos[-1] > 0.02) if len(qpos) >= 8 else True
        agents_dict[idx] = AgentState(
            agent_id=idx,
            base_pose=base_pose,
            qpos=qpos,
            tcp_pose=tcp_pose,
            gripper_open=gripper_open,
        )

    # 2. Scene objects & annotations
    objects_dict: Dict[str, ObjectState] = {}
    annotations = getattr(base_env, "annotation_data", {}) or {}
    scene_builder = getattr(base_env, "scene_builder", None)
    candidate_objs: Dict[str, Any] = {}
    if scene_builder is not None:
        if getattr(scene_builder, "movable_objects", None):
            candidate_objs.update(scene_builder.movable_objects)
        if getattr(scene_builder, "scene_objects", None):
            for k, v in scene_builder.scene_objects.items():
                if k not in ("table", "ground"):
                    candidate_objs.setdefault(k, v)
    # Also scan common task actor attributes (cubeA, cubeB, cubeC, goal_region, etc.)
    for attr in ("cubeA", "cubeB", "cubeC", "cube", "goal_region", "camera", "meat", "barrier", "pot", "shoe", "hammer"):
        if hasattr(base_env, attr) and attr not in candidate_objs:
            candidate_objs[attr] = getattr(base_env, attr)

    for name, actor in candidate_objs.items():
        if not hasattr(actor, "pose"):
            continue
        pose7d = _extract_pose7d(actor.pose)
        ann = annotations.get(name)
        if ann and "extents" in ann:
            scale = np.asarray(ann.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
            half_ext = 0.5 * np.asarray(ann["extents"], dtype=np.float64) * scale
        else:
            half_ext = np.array([0.04, 0.04, 0.04], dtype=np.float64)
        objects_dict[name] = ObjectState(
            name=name,
            pose=pose7d,
            half_extents=half_ext,
            annotation=ann,
            is_static=(name == "goal_region"),
        )

    # 3. Optional RGB & depth images from ManiSkill observation dict
    rgb_images: Dict[str, np.ndarray] = {}
    depth_images: Dict[str, np.ndarray] = {}
    camera_params: Dict[str, Dict[str, np.ndarray]] = {}
    if isinstance(obs, dict) and "sensor_data" in obs:
        for cam_name, cam_obs in obs["sensor_data"].items():
            if "rgb" in cam_obs:
                img = cam_obs["rgb"]
                if hasattr(img, "cpu"):
                    img = img.cpu().numpy()
                img = np.asarray(img)
                if img.ndim == 4:
                    img = img[0]
                rgb_images[cam_name] = img
            if "depth" in cam_obs:
                d = cam_obs["depth"]
                if hasattr(d, "cpu"):
                    d = d.cpu().numpy()
                d = np.asarray(d, dtype=np.float64)
                if d.ndim == 4:
                    d = d[0]
                # ManiSkill depth is in millimeters if int16
                if np.nanmax(d) > 50.0:
                    d = d / 1000.0
                depth_images[cam_name] = d
    if isinstance(obs, dict) and "sensor_param" in obs:
        for cam_name, pdict in obs["sensor_param"].items():
            entry: Dict[str, np.ndarray] = {}
            for k in ("intrinsic_cv", "cam2world_gl", "extrinsic_cv"):
                if k in pdict:
                    arr = pdict[k]
                    if hasattr(arr, "cpu"):
                        arr = arr.cpu().numpy()
                    arr = np.asarray(arr, dtype=np.float64)
                    if arr.ndim == 3:
                        arr = arr[0]
                    if k == "intrinsic_cv":
                        entry["intrinsic"] = arr
                    elif k == "cam2world_gl":
                        entry["cam2world"] = arr
            if entry:
                camera_params[cam_name] = entry

    return SceneState(
        task_name=task_name,
        task_instruction=task_instruction or f"Complete the {task_name} task.",
        agents=agents_dict,
        objects=objects_dict,
        rgb_images=rgb_images,
        depth_images=depth_images,
        camera_params=camera_params,
        step_count=int(getattr(base_env, "elapsed_steps", 0)),
    )


class MotionPrimitiveExecutor:
    """Translates RoboBrain ``SubgoalPlan`` primitives into candidate trajectories
    and (once validated by RoboChecker) executes them on the environment.
    """

    def __init__(
        self,
        env: Optional[Any] = None,
        planner: Optional[Any] = None,
        default_move_steps: int = 25,
        gripper_steps: int = 10,
    ):
        self.env = env
        self.planner = planner
        self.default_move_steps = int(default_move_steps)
        self.gripper_steps = int(gripper_steps)

    def _resolve_target_pose(
        self,
        action: PrimitiveAction,
        current_tcp: np.ndarray,
        scene_state: SceneState,
    ) -> Tuple[np.ndarray, Optional[str], Optional[Any]]:
        """Resolve a primitive action into a 7D world target pose + object/contact metadata."""
        prim = action.primitive.lower()
        params = action.params or {}
        offset = np.asarray(params.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)

        if prim == "move_to_contact":
            obj_name = params["object"]
            obj = scene_state.objects[obj_name]
            contact_spec = params.get("contact_id", params.get("contact_point", 0))
            pre_dis = float(params.get("pre_dis", 0.0))
            cid, _ = resolve_contact_point_id(obj, contact_spec)
            if cid is not None and obj.annotation and obj.annotation.get("contact_points_pose"):
                pose = compute_world_contact_pose(
                    obj.pose, obj.annotation, contact_id=cid, pre_dis=pre_dis
                )
            else:
                # Top-down grasp on unannotated object
                pose = np.concatenate([obj.pose[:3], np.array([0.0, 1.0, 0.0, 0.0])])
            pose[:3] += offset
            return pose, obj_name, contact_spec

        if prim == "move_to_target":
            obj_name = params["object"]
            obj = scene_state.objects[obj_name]
            target_id = int(params.get("target_id", 0))
            pre_dis = float(params.get("pre_dis", 0.0))
            if obj.annotation and obj.annotation.get("target_pose"):
                pose = compute_world_target_pose(
                    obj.pose, obj.annotation, target_id=target_id, pre_dis=pre_dis
                )
            else:
                pose = np.concatenate([obj.pose[:3], current_tcp[3:7]])
            pose[:3] += offset
            return pose, obj_name, "target"

        if prim == "move_to_grasp_obb":
            obj_name = params["object"]
            obj = scene_state.objects[obj_name]
            if self.planner is not None and self.env is not None:
                base_env = getattr(self.env, "unwrapped", self.env)
                actor = getattr(base_env, obj_name, None)
                if actor is not None and hasattr(self.planner, "get_grasp_pose_from_obb"):
                    pose = np.asarray(
                        self.planner.get_grasp_pose_from_obb(actor, action.agent_id),
                        dtype=np.float64,
                    )
                    pose[:3] += offset
                    return pose, obj_name, "obb_center"
            # Kinematic top-down grasp pose (gripper +Z pointing world -Z)
            pose = np.concatenate([obj.pose[:3], np.array([0.0, 1.0, 0.0, 0.0])])
            pose[:3] += offset
            return pose, obj_name, "obb_center"

        if prim == "move_for_stack":
            target_name = params["target_object"]
            obj = scene_state.objects[target_name]
            height_offset = float(params.get("height_offset", 0.05))
            pose = current_tcp.copy()
            pose[:3] = obj.pose[:3] + np.array([0.0, 0.0, height_offset]) + offset
            return pose, target_name, "stack_top"

        if prim == "move_relative":
            delta = np.asarray(params.get("delta", [0.0, 0.0, 0.0]), dtype=np.float64)
            pose = current_tcp.copy()
            pose[:3] += delta
            if "quat" in params:
                pose[3:7] = np.asarray(params["quat"], dtype=np.float64)
            return pose, params.get("object"), None

        if prim == "move_to_pose":
            raw_pose = np.asarray(params["pose"], dtype=np.float64)
            if len(raw_pose) == 3:
                pose = np.concatenate([raw_pose, current_tcp[3:7]])
            else:
                pose = raw_pose[:7].copy()
            pose[:3] += offset
            return pose, params.get("object"), params.get("contact_point")

        raise ValueError(f"Unsupported move primitive: {action.primitive!r}")

    def _plan_single_segment(
        self,
        agent_state: AgentState,
        current_qpos: np.ndarray,
        current_tcp: np.ndarray,
        target_pose: np.ndarray,
        gripper_val: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
        """Plan one continuous segment from current state to ``target_pose``.

        Uses live ``FlexiblePlanner.plan_screw`` when attached to ManiSkill, or
        smooth Cartesian/kinematic interpolation in standalone mode.
        """
        if self.planner is not None and hasattr(self.planner, "planner"):
            try:
                res = self.planner.planner[agent_state.agent_id].plan_screw(
                    np.asarray(target_pose, dtype=np.float64),
                    current_qpos,
                    time_step=self.planner.base_env.control_timestep,
                    use_point_cloud=self.planner.use_point_cloud,
                )
                if res.get("status") == "Success":
                    q_seq = np.asarray(res["position"], dtype=np.float64)
                    T = len(q_seq)
                    tcp_seq = np.zeros((T, 7), dtype=np.float64)
                    for i in range(T):
                        _, T_tcp = panda_forward_kinematics(q_seq[i], agent_state.base_pose)
                        tcp_seq[i, :3] = T_tcp[:3, 3]
                        tcp_seq[i, 3:7] = mat_to_quat(T_tcp[:3, :3])
                    g_seq = np.full(T, gripper_val, dtype=np.float64)
                    return q_seq, tcp_seq, g_seq, res
            except Exception:
                pass

        # Standalone smooth kinematic trajectory (TCP SLERP + proportional step count)
        dist = float(np.linalg.norm(target_pose[:3] - current_tcp[:3]))
        n_steps = max(10, int(np.ceil(dist / 0.015))) if dist > 1e-4 else 8
        n_steps = min(n_steps, max(self.default_move_steps * 2, 40))
        tcp_seq = _interpolate_tcp_poses(current_tcp, target_pose, n_steps)
        # Keep zero-padded qpos so DynamicOccupancyModel uses exact TCP-consistent arm skeleton
        q_seq = np.zeros((n_steps, 7), dtype=np.float64)
        g_seq = np.full(n_steps, gripper_val, dtype=np.float64)
        return q_seq, tcp_seq, g_seq, None

    def plan_subgoal(
        self,
        plan: SubgoalPlan,
        scene_state: SceneState,
    ) -> MultiAgentTrajectory:
        """Convert a ``SubgoalPlan`` into a scheduled ``MultiAgentTrajectory`` (dry-run)."""
        # Group agents by execution phase (agents with same phase start simultaneously)
        phase_map: Dict[int, List[int]] = {}
        for aid in sorted(scene_state.agents.keys()):
            sg = plan.subgoals.get(aid)
            p = sg.phase if sg is not None else 0
            phase_map.setdefault(p, []).append(aid)

        ordered_phases: List[List[int]] = []
        trajectories: Dict[int, AgentTrajectory] = {}
        cursor_step = 0

        for phase_idx in sorted(phase_map.keys()):
            phase_agents = sorted(phase_map[phase_idx])
            phase_max_len = 0
            active_in_phase: List[int] = []

            for aid in phase_agents:
                agent_state = scene_state.agents[aid]
                sg: Optional[AgentSubgoal] = plan.subgoals.get(aid)
                actions = sg.actions if sg is not None else []

                if not actions or all(a.primitive.lower() in ("wait", "hold", "stay") for a in actions):
                    wait_steps = sum(int(a.params.get("steps", 1)) for a in actions) if actions else 1
                    wait_steps = max(1, wait_steps)
                    q_seq = np.repeat(agent_state.qpos[:7][None, :], wait_steps, axis=0)
                    tcp_seq = np.repeat(agent_state.tcp_pose[None, :], wait_steps, axis=0)
                    g_val = 1.0 if agent_state.gripper_open else -1.0
                    g_seq = np.full(wait_steps, g_val, dtype=np.float64)
                    link_pos = np.repeat(
                        approximate_arm_skeleton_from_tcp(agent_state.base_pose, agent_state.tcp_pose)[None, :, :],
                        wait_steps,
                        axis=0,
                    )
                    trajectories[aid] = AgentTrajectory(
                        agent_id=aid,
                        qpos_seq=q_seq,
                        tcp_poses=tcp_seq,
                        gripper_seq=g_seq,
                        start_step=cursor_step,
                        end_step=cursor_step + wait_steps,
                        is_idle=True,
                        action_type="wait",
                        link_positions=link_pos,
                    )
                    continue

                active_in_phase.append(aid)
                cur_q = agent_state.qpos.copy()
                cur_tcp = agent_state.tcp_pose.copy()
                g_val = 1.0 if agent_state.gripper_open else -1.0

                q_chunks: List[np.ndarray] = []
                tcp_chunks: List[np.ndarray] = []
                g_chunks: List[np.ndarray] = []
                raw_results: List[Dict[str, Any]] = []
                last_obj: Optional[str] = None
                last_contact: Optional[Any] = None
                last_action_type = "move"

                for act in actions:
                    prim = act.primitive.lower()
                    if prim in ("wait", "hold", "stay"):
                        steps = max(1, int(act.params.get("steps", 10)))
                        q_chunks.append(np.repeat(cur_q[:7][None, :], steps, axis=0))
                        tcp_chunks.append(np.repeat(cur_tcp[None, :], steps, axis=0))
                        g_chunks.append(np.full(steps, g_val, dtype=np.float64))
                    elif prim == "open_gripper":
                        steps = int(act.params.get("steps", self.gripper_steps))
                        g_seq = np.linspace(g_val, 1.0, steps)
                        g_val = 1.0
                        q_chunks.append(np.repeat(cur_q[:7][None, :], steps, axis=0))
                        tcp_chunks.append(np.repeat(cur_tcp[None, :], steps, axis=0))
                        g_chunks.append(g_seq)
                        last_action_type = "release"
                    elif prim == "close_gripper":
                        steps = int(act.params.get("steps", self.gripper_steps))
                        g_seq = np.linspace(g_val, -1.0, steps)
                        g_val = -1.0
                        q_chunks.append(np.repeat(cur_q[:7][None, :], steps, axis=0))
                        tcp_chunks.append(np.repeat(cur_tcp[None, :], steps, axis=0))
                        g_chunks.append(g_seq)
                        last_action_type = "grasp"
                    else:
                        target_pose, obj_name, contact_spec = self._resolve_target_pose(
                            act, cur_tcp, scene_state
                        )
                        if obj_name is not None:
                            last_obj = obj_name
                        if contact_spec is not None:
                            last_contact = contact_spec
                        q_seg, tcp_seg, g_seg, raw_res = self._plan_single_segment(
                            agent_state, cur_q, cur_tcp, target_pose, g_val
                        )
                        q_chunks.append(q_seg)
                        tcp_chunks.append(tcp_seg)
                        g_chunks.append(g_seg)
                        if raw_res is not None:
                            raw_results.append(raw_res)
                            cur_q = np.concatenate([q_seg[-1], cur_q[7:]]) if len(cur_q) > 7 else q_seg[-1]
                        cur_tcp = tcp_seg[-1].copy()
                        last_action_type = prim

                q_full = np.vstack(q_chunks)
                tcp_full = np.vstack(tcp_chunks)
                g_full = np.concatenate(g_chunks)

                # Precompute link positions along the planned trajectory
                if np.any(np.abs(q_full[:, :7]) > 1e-8) and raw_results:
                    link_pos = np.array(
                        [panda_forward_kinematics(q_full[i], agent_state.base_pose)[0] for i in range(len(q_full))]
                    )
                else:
                    link_pos = np.array(
                        [
                            approximate_arm_skeleton_from_tcp(agent_state.base_pose, tcp_full[i])
                            for i in range(len(tcp_full))
                        ]
                    )

                trajectories[aid] = AgentTrajectory(
                    agent_id=aid,
                    qpos_seq=q_full,
                    tcp_poses=tcp_full,
                    gripper_seq=g_full,
                    start_step=cursor_step,
                    end_step=cursor_step + len(q_full),
                    is_idle=False,
                    target_object=last_obj,
                    target_contact=last_contact,
                    target_pose=tcp_full[-1].copy(),
                    action_type=last_action_type,
                    link_positions=link_pos,
                    raw_plan_results=raw_results,
                )
                phase_max_len = max(phase_max_len, len(q_full))

            if active_in_phase:
                ordered_phases.append(active_in_phase)
                cursor_step += phase_max_len

        return MultiAgentTrajectory(trajectories=trajectories, phases=ordered_phases)

    def execute_trajectory(
        self,
        ma_traj: MultiAgentTrajectory,
        plan: SubgoalPlan,
    ) -> Dict[str, Any]:
        """Execute a validated ``MultiAgentTrajectory`` on the attached environment."""
        if self.env is None:
            return {"executed_steps": ma_traj.total_steps, "success": False}

        # Standalone MockRoboFactoryEnv path
        if hasattr(self.env, "execute_multi_agent_trajectory"):
            return self.env.execute_multi_agent_trajectory(ma_traj, plan)

        # Live ManiSkill + PandaArmMotionPlanningSolver path
        if self.planner is None:
            raise RuntimeError("Live ManiSkill execution requires a PandaArmMotionPlanningSolver instance.")

        last_info: Dict[str, Any] = {}
        # Group subgoals by phase and execute via planner
        phase_map: Dict[int, List[int]] = {}
        for aid, sg in plan.subgoals.items():
            if sg.actions and not all(a.primitive.lower() in ("wait", "hold", "stay") for a in sg.actions):
                phase_map.setdefault(sg.phase, []).append(aid)

        for phase_idx in sorted(phase_map.keys()):
            aids = sorted(phase_map[phase_idx])
            max_actions = max(len(plan.subgoals[a].actions) for a in aids)
            for act_idx in range(max_actions):
                move_ids, move_poses = [], []
                open_ids, close_ids = [], []
                scene_now = extract_scene_state_from_env(self.env)
                for aid in aids:
                    actions = plan.subgoals[aid].actions
                    if act_idx >= len(actions):
                        continue
                    act = actions[act_idx]
                    prim = act.primitive.lower()
                    if prim == "open_gripper":
                        open_ids.append(aid)
                    elif prim == "close_gripper":
                        close_ids.append(aid)
                    elif prim in ("wait", "hold", "stay"):
                        continue
                    else:
                        pose, _, _ = self._resolve_target_pose(
                            act, scene_now.agents[aid].tcp_pose, scene_now
                        )
                        move_ids.append(aid)
                        move_poses.append(pose)
                if move_ids:
                    res = self.planner.move_to_pose_with_screw(pose=move_poses, move_id=move_ids)
                    if isinstance(res, tuple) and len(res) >= 6:
                        last_info = res[-1]
                if close_ids:
                    res = self.planner.close_gripper(close_id=close_ids)
                    if isinstance(res, tuple) and len(res) >= 5:
                        last_info = res[-1]
                if open_ids:
                    res = self.planner.open_gripper(open_id=open_ids)
                    if isinstance(res, tuple) and len(res) >= 5:
                        last_info = res[-1]

        return {"executed_steps": ma_traj.total_steps, "info": last_info}
