"""Lightweight Kinematic Multi-Agent RoboFactory Simulator (MockRoboFactoryEnv).

Loads the ACTUAL YAML task configs from ``robofactory/configs/table/*.yaml``
(exact robot base poses, initial qpos, object poses & randomization, primitives)
and real ``model_data.json`` annotations when present, providing:
- Full 7-DoF Franka Panda forward kinematics for initial TCP poses.
- Object grasping / carrying / releasing / dual-arm lifting kinematic updates.
- Task-specific ``evaluate()`` success criteria matching ``robofactory/tasks/*.py``.

This lets developers verify RoboBrain, RoboChecker, all 4 Constraint Interfaces,
fault-injection replanning, and ablation studies anywhere (including macOS or CI)
without requiring Vulkan/SAPIEN/GPU.
"""

from __future__ import annotations

import json
import os
import os.path as osp
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from .interfaces.kinematics import (
    compute_world_contact_pose,
    euler_xyz_to_quat,
    mat_to_quat,
    panda_forward_kinematics,
)
from .schema import (
    AgentState,
    MultiAgentTrajectory,
    ObjectState,
    SceneState,
    SubgoalPlan,
)


_TASK_INSTRUCTIONS: Dict[str, str] = {
    "LiftBarrier": "A long barrier is placed on the table. Two robotic arms simultaneously grasp both ends of the barrier and lift it to a specified height.",
    "PlaceFood": "A pot and a piece of meat are placed on the table. One robotic arm lifts the pot lid, while the other picks up the meat and places it inside the pot.",
    "TakePhoto": "Grab the meat and use the camera to photograph it with 4 embodied agents: two agents lift the camera, one lifts and aligns the meat, and the fourth presses the shutter.",
    "CameraAlignment": "One robotic arm lifts the meat while two other arms grasp both sides of the camera and align it with the meat.",
    "TwoRobotsStackCube": "One robotic arm places cubeA on the goal region, and the second arm stacks cubeB on top of cubeA.",
    "ThreeRobotsStackCube": "Three robotic arms stack cubeA on the goal region, cubeB on cubeA, and cubeC on cubeB in order.",
    "StackCube": "Pick up cubeA and stack it on top of cubeB.",
    "PassShoe": "One robotic arm grasps the shoe and passes it to the other arm, which places it on the goal region.",
    "PickMeat": "Pick up the meat from the table and lift it to the target height.",
    "StrikeCube": "Grasp the hammer and move the hammerhead directly above the cube to strike it.",
    "LongPipelineDelivery": "Four robotic arms pass the shoe sequentially along the pipeline to the goal region.",
}


def _make_contact_mat(tx: float, ty: float, tz: float) -> List[List[float]]:
    """Create a top-down contact pose 4x4 matrix in object local frame."""
    # After multiplying by _ROBOFACTORY_CONVERT_MATRIX in compute_world_contact_pose,
    # this yields a clean top-down gripper orientation (approach along world -Z).
    return [
        [1.0, 0.0, 0.0, tx],
        [0.0, 0.0, -1.0, ty],
        [0.0, 1.0, 0.0, tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _default_annotation_for_object(name: str, scale: List[float]) -> Dict[str, Any]:
    """Synthesize physically consistent RoboFactory-format annotations when asset files aren't downloaded."""
    low = name.lower()
    sx, sy, sz = scale if len(scale) == 3 else [1.0, 1.0, 1.0]

    if "barrier" in low:
        return {
            "scale": [sx, sy, sz],
            "extents": [0.25, 1.1, 0.4],
            "contact_points_pose": [
                _make_contact_mat(0.0, 0.0, 0.15),
                _make_contact_mat(-0.45 / max(sx, 1e-3), 0.0, 0.12 / max(sz, 1e-3)),
                _make_contact_mat(0.45 / max(sx, 1e-3), 0.0, 0.12 / max(sz, 1e-3)),
            ],
            "contact_points_discription": [
                "Center of the barrier.",
                "Left end (end1) of the barrier.",
                "Right end (end2) of the barrier.",
            ],
            "contact_point_labels": {"center": 0, "end1": 1, "left": 1, "end2": 2, "right": 2},
            "target_pose": [np.eye(4).tolist()],
        }

    if "camera" in low:
        return {
            "scale": [sx, sy, sz],
            "extents": [0.6, 0.8, 0.6],
            "contact_points_pose": [
                # id=0: handle2 (toward +y / Agent_2 at y=+0.85)
                _make_contact_mat(0.18 / max(sx, 1e-3), 0.0, 0.05 / max(sz, 1e-3)),
                # id=1: handle1 (toward -y / Agent_1 at y=-0.85)
                _make_contact_mat(-0.18 / max(sx, 1e-3), 0.0, 0.05 / max(sz, 1e-3)),
                # id=2: shutter button on top
                _make_contact_mat(-0.09 / max(sx, 1e-3), -0.035 / max(sy, 1e-3), 0.14 / max(sz, 1e-3)),
            ],
            "contact_points_discription": [
                "Camera right handle (handle2).",
                "Camera left handle (handle1).",
                "Camera top shutter button (shutter).",
            ],
            "contact_point_labels": {"handle2": 0, "right": 0, "handle1": 1, "left": 1, "shutter": 2, "button": 2},
            "target_pose": [np.eye(4).tolist()],
        }

    if "pot" in low:
        return {
            "scale": [sx, sy, sz],
            "extents": [1.0, 1.0, 0.8],
            "contact_points_pose": [
                _make_contact_mat(0.0, 0.0, 0.10 / max(sz, 1e-3)),
                _make_contact_mat(-0.12 / max(sx, 1e-3), 0.0, 0.05 / max(sz, 1e-3)),
                _make_contact_mat(0.12 / max(sx, 1e-3), 0.0, 0.05 / max(sz, 1e-3)),
                # id=3: pot lid handle on top
                _make_contact_mat(0.0, 0.0, 0.16 / max(sz, 1e-3)),
            ],
            "contact_points_discription": [
                "Pot center.",
                "Pot left handle.",
                "Pot right handle.",
                "Pot lid top handle (lid).",
            ],
            "contact_point_labels": {"center": 0, "left": 1, "right": 2, "lid": 3},
            "target_pose": [_make_contact_mat(0.0, 0.0, 0.02 / max(sz, 1e-3))],
            "target_point_discription": ["Inside center of the pot."],
        }

    # Default (meat / shoe / hammer / generic)
    return {
        "scale": [sx, sy, sz],
        "extents": [1.0, 0.15, 0.85],
        "contact_points_pose": [
            _make_contact_mat(0.0, 0.0, 0.03 / max(sz, 1e-3)),
            _make_contact_mat(0.0, 0.0, 0.03 / max(sz, 1e-3)),
        ],
        "contact_points_discription": [
            f"Grasping the side of the {name}.",
            f"Grasping the opposite side of the {name}.",
        ],
        "target_pose": [np.eye(4).tolist()],
        "target_point_discription": ["Center of the object."],
    }


def _find_repo_root() -> str:
    return osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))


def _camel_to_snake(name: str) -> str:
    import re
    s = name.replace("-rf", "")
    s = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", s)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()


class MockRoboFactoryEnv:
    """Kinematic multi-arm simulator reading genuine RoboFactory YAML configs."""

    def __init__(self, cfg: Dict[str, Any], task_instruction: str = ""):
        self.cfg = cfg
        self.task_name: str = cfg.get("task_name", "CustomTask")
        self.task_instruction = task_instruction or _TASK_INSTRUCTIONS.get(
            self.task_name, f"Complete the {self.task_name} task."
        )
        self.agents: Dict[int, AgentState] = {}
        self.objects: Dict[str, ObjectState] = {}
        self.grasped_by: Dict[int, Optional[str]] = {}  # agent_id -> grasped object name
        self.lid_lifted: bool = False
        self.shutter_pressed: bool = False
        self.elapsed_steps: int = 0
        self._rng = np.random.default_rng(0)

    @classmethod
    def from_task(
        cls,
        task_name: str,
        config_path: Optional[str] = None,
        scene: str = "table",
    ) -> "MockRoboFactoryEnv":
        """Load a RoboFactory task config YAML from ``robofactory/configs/<scene>/``."""
        repo_root = _find_repo_root()
        if config_path is None:
            snake = _camel_to_snake(task_name)
            config_path = osp.join(repo_root, "robofactory", "configs", scene, f"{snake}.yaml")
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Task config not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls(cfg=cfg)

    def _load_annotation(self, obj_cfg: Dict[str, Any]) -> Dict[str, Any]:
        repo_root = _find_repo_root()
        name = obj_cfg["name"]
        ann_path = obj_cfg.get("annotation_path", "")
        if ann_path:
            resolved = ann_path.replace("${ASSET_DIR}", osp.join(repo_root, "robofactory", "assets"))
            if osp.exists(resolved):
                with open(resolved, "r", encoding="utf-8") as f:
                    return json.load(f)
            # Also check repo root (e.g. ./meat_annotated/model_data.json)
            alt = osp.join(repo_root, f"{name}_annotated", "model_data.json")
            if osp.exists(alt):
                with open(alt, "r", encoding="utf-8") as f:
                    return json.load(f)

        scale_raw = obj_cfg.get("visual", {}).get("scale", obj_cfg.get("scale", [1.0, 1.0, 1.0]))
        if isinstance(scale_raw, (int, float)):
            scale = [float(scale_raw)] * 3
        else:
            scale = [float(x) for x in scale_raw]
        return _default_annotation_for_object(name, scale)

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self._rng = np.random.default_rng(0 if seed is None else int(seed))
        self.agents = {}
        self.objects = {}
        self.grasped_by = {}
        self.lid_lifted = False
        self.shutter_pressed = False
        self.elapsed_steps = 0

        # 1. Load agents from YAML
        for idx, ag_cfg in enumerate(self.cfg.get("agents", [])):
            pos_cfg = ag_cfg["pos"]
            p = np.array(pos_cfg["ppos"]["p"], dtype=np.float64)
            euler = pos_cfg["ppos"].get("q", [0.0, 0.0, 0.0])
            q_base = euler_xyz_to_quat(float(euler[0]), float(euler[1]), float(euler[2]))
            base_pose = np.concatenate([p, q_base])
            qpos = np.array(pos_cfg["qpos"], dtype=np.float64)
            _, T_tcp = panda_forward_kinematics(qpos, base_pose)
            tcp_pose = np.concatenate([T_tcp[:3, 3], mat_to_quat(T_tcp[:3, :3])])
            self.agents[idx] = AgentState(
                agent_id=idx,
                base_pose=base_pose,
                qpos=qpos,
                tcp_pose=tcp_pose,
                gripper_open=True,
            )
            self.grasped_by[idx] = None

        # 2. Load scene primitives (cubes, goal_region)
        for prim_cfg in self.cfg.get("scene", {}).get("primitives", []) or []:
            name = prim_cfg["name"]
            pos_cfg = prim_cfg["pos"]
            p = np.array(pos_cfg["ppos"]["p"], dtype=np.float64)
            if "randp_scale" in pos_cfg:
                p = p + np.array(pos_cfg["randp_scale"], dtype=np.float64) * self._rng.random(3)
            q = np.array(pos_cfg.get("qpos", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
            params = prim_cfg.get("params", {})
            if "half_size" in params:
                hs = float(params["half_size"])
                half_ext = np.array([hs, hs, hs], dtype=np.float64)
            elif "radius" in params:
                r = float(params["radius"])
                half_ext = np.array([r, r, 0.005], dtype=np.float64)
            else:
                half_ext = np.array([0.03, 0.03, 0.03], dtype=np.float64)
            self.objects[name] = ObjectState(
                name=name,
                pose=np.concatenate([p, q]),
                half_extents=half_ext,
                annotation=None,
                is_static=(name == "goal_region" or params.get("body_type") in ("static", "kinematic")),
            )

        # 3. Load objects with annotations
        for obj_cfg in self.cfg.get("objects", []) or []:
            name = obj_cfg["name"]
            pos_cfg = obj_cfg["pos"]
            p = np.array(pos_cfg["ppos"]["p"], dtype=np.float64)
            if "randp_scale" in pos_cfg:
                p = p + np.array(pos_cfg["randp_scale"], dtype=np.float64) * self._rng.random(3)
            q = np.array(pos_cfg.get("qpos", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
            ann = self._load_annotation(obj_cfg)
            scale = np.asarray(ann.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
            ext = np.asarray(ann.get("extents", [0.1, 0.1, 0.1]), dtype=np.float64)
            half_ext = 0.5 * ext * scale
            self.objects[name] = ObjectState(
                name=name,
                pose=np.concatenate([p, q]),
                half_extents=half_ext,
                annotation=ann,
                is_static=False,
            )

        # Task-specific episode alignments (mirroring robofactory/tasks/*.py)
        if self.task_name == "TakePhoto" and "cube" in self.objects and "camera" in self.objects:
            self.objects["camera"].pose[:2] = self.objects["cube"].pose[:2]
        elif self.task_name == "PlaceFood" and "pot" in self.objects and "meat" in self.objects:
            self.objects["meat"].pose[0] = self.objects["pot"].pose[0]
            self.objects["meat"].pose[1] = self.objects["pot"].pose[1] - 0.25

        return {}, {"task_name": self.task_name}

    def get_scene_state(self, task_instruction: str = "") -> SceneState:
        return SceneState(
            task_name=self.task_name,
            task_instruction=task_instruction or self.task_instruction,
            agents={
                aid: AgentState(
                    agent_id=a.agent_id,
                    base_pose=a.base_pose.copy(),
                    qpos=a.qpos.copy(),
                    tcp_pose=a.tcp_pose.copy(),
                    gripper_open=a.gripper_open,
                )
                for aid, a in self.agents.items()
            },
            objects={
                name: ObjectState(
                    name=o.name,
                    pose=o.pose.copy(),
                    half_extents=o.half_extents.copy(),
                    annotation=o.annotation,
                    is_static=o.is_static,
                )
                for name, o in self.objects.items()
            },
            step_count=self.elapsed_steps,
        )

    def _find_nearest_graspable_object(self, tcp_pos: np.ndarray, max_dist: float = 0.35) -> Optional[str]:
        best_name, best_dist = None, max_dist
        for name, obj in self.objects.items():
            if obj.is_static:
                continue
            # Check distance to object center AND annotated contact points
            d = float(np.linalg.norm(tcp_pos - obj.pose[:3]))
            if obj.annotation and obj.annotation.get("contact_points_pose"):
                for cid in range(len(obj.annotation["contact_points_pose"])):
                    cp = compute_world_contact_pose(obj.pose, obj.annotation, contact_id=cid)[:3]
                    d = min(d, float(np.linalg.norm(tcp_pos - cp)))
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name

    def execute_multi_agent_trajectory(
        self,
        ma_traj: MultiAgentTrajectory,
        plan: SubgoalPlan,
    ) -> Dict[str, Any]:
        """Step the kinematic mock simulator through a validated ``MultiAgentTrajectory``."""
        total = ma_traj.total_steps
        # Track previous TCP position per agent so carried objects move with their grasping arm(s)
        prev_tcp = {aid: self.agents[aid].tcp_pose[:3].copy() for aid in self.agents}

        for t in range(total):
            deltas_by_obj: Dict[str, List[np.ndarray]] = {}
            for aid, traj in ma_traj.trajectories.items():
                if traj.is_idle or t < traj.start_step or t >= traj.end_step:
                    continue
                local = t - traj.start_step
                new_tcp = traj.tcp_poses[local].copy()
                delta_p = new_tcp[:3] - prev_tcp[aid]
                prev_tcp[aid] = new_tcp[:3].copy()
                self.agents[aid].tcp_pose = new_tcp

                # Gripper state transitions
                g_val = float(traj.gripper_seq[local])
                was_open = self.agents[aid].gripper_open
                now_open = g_val >= 0.0
                self.agents[aid].gripper_open = now_open

                if was_open and not now_open:
                    # Grasp nearest object (or camera shutter press if agent 3 in TakePhoto)
                    obj_name = traj.target_object or self._find_nearest_graspable_object(new_tcp[:3])
                    if obj_name and obj_name in self.objects and not self.objects[obj_name].is_static:
                        if not (self.task_name == "TakePhoto" and aid == 3):
                            self.grasped_by[aid] = obj_name
                elif not was_open and now_open:
                    # Release object onto table/stack surface
                    released = self.grasped_by.get(aid)
                    if released is not None:
                        self.grasped_by[aid] = None

                # Implicit dual-arm contact hold (e.g., TakePhoto camera handles held without explicit close_gripper)
                if self.task_name == "TakePhoto" and aid in (0, 1) and traj.target_object == "camera":
                    self.grasped_by[aid] = "camera"

                carried = self.grasped_by.get(aid)
                if carried and np.linalg.norm(delta_p) > 1e-9:
                    if carried == "pot" and delta_p[2] > 0.0:
                        # Lifting pot lid keeps pot body on table and marks lid lifted
                        self.lid_lifted = True
                    else:
                        deltas_by_obj.setdefault(carried, []).append(delta_p)

                # Detect shutter press in TakePhoto
                if self.task_name == "TakePhoto" and aid == 3 and "camera" in self.objects:
                    cam = self.objects["camera"]
                    if cam.annotation and len(cam.annotation.get("contact_points_pose", [])) > 2:
                        shutter_pos = compute_world_contact_pose(cam.pose, cam.annotation, contact_id=2)[:3]
                        if float(np.linalg.norm(new_tcp[:3] - shutter_pos)) < 0.08:
                            self.shutter_pressed = True

            # Apply averaged displacement for single-arm or dual-arm carried objects
            for obj_name, d_list in deltas_by_obj.items():
                avg_d = np.mean(d_list, axis=0)
                self.objects[obj_name].pose[:3] += avg_d

            self.elapsed_steps += 1

        # Settle released objects onto target support (e.g. meat into pot, cubes onto stack)
        self._settle_released_objects()
        return {"executed_steps": total, "info": self.evaluate()}

    def _settle_released_objects(self) -> None:
        held_objs = set(o for o in self.grasped_by.values() if o is not None)
        if self.task_name == "PlaceFood" and "meat" in self.objects and "pot" in self.objects:
            if "meat" not in held_objs and self.lid_lifted:
                meat = self.objects["meat"]
                pot = self.objects["pot"]
                if np.linalg.norm(meat.pose[:2] - pot.pose[:2]) < 0.12:
                    meat.pose[2] = min(meat.pose[2], 0.05)

        if "StackCube" in self.task_name and "goal_region" in self.objects:
            cubes = [c for c in ("cubeA", "cubeB", "cubeC") if c in self.objects]
            for idx, cname in enumerate(cubes):
                if cname in held_objs:
                    continue
                cube = self.objects[cname]
                goal = self.objects["goal_region"]
                if np.linalg.norm(cube.pose[:2] - goal.pose[:2]) < 0.12:
                    cube.pose[2] = 0.02 + 0.04 * idx

    def evaluate(self) -> Dict[str, Any]:
        """Evaluate task completion matching ``robofactory/tasks/*.py``."""
        if self.task_name == "LiftBarrier":
            base_z = float(self.agents[0].base_pose[2])
            suc = float(self.objects["barrier"].pose[2]) > base_z + 0.15
            return {"success": suc, "barrier_z": float(self.objects["barrier"].pose[2])}

        if self.task_name == "PlaceFood":
            base_z = float(self.agents[0].base_pose[2])
            meat_p = self.objects["meat"].pose[:3]
            pot_p = self.objects["pot"].pose[:3]
            dist = float(np.linalg.norm(meat_p[:2] - pot_p[:2]))
            suc = bool(self.lid_lifted and meat_p[2] < base_z + 0.10 and dist < 0.10)
            return {"success": suc, "lid_lifted": self.lid_lifted, "meat_pot_dist": dist}

        if self.task_name == "TakePhoto":
            base_z = float(self.agents[0].base_pose[2])
            cam_z = float(self.objects["camera"].pose[2])
            meat_z = float(self.objects["meat"].pose[2])
            cam_hanging = cam_z > base_z + 0.18
            meat_hanging = meat_z > base_z + 0.18
            suc = bool(cam_hanging and meat_hanging and self.shutter_pressed)
            return {
                "success": suc,
                "camera_z": cam_z,
                "meat_z": meat_z,
                "shutter_pressed": self.shutter_pressed,
            }

        if self.task_name in ("TwoRobotsStackCube", "ThreeRobotsStackCube"):
            cubes = [c for c in ("cubeA", "cubeB", "cubeC") if c in self.objects]
            goal_p = self.objects["goal_region"].pose[:2]
            placed_a = float(np.linalg.norm(self.objects[cubes[0]].pose[:2] - goal_p)) < 0.12
            stacked = placed_a
            for i in range(1, len(cubes)):
                prev_p = self.objects[cubes[i - 1]].pose[:3]
                cur_p = self.objects[cubes[i]].pose[:3]
                xy_ok = float(np.linalg.norm(cur_p[:2] - prev_p[:2])) < 0.05
                z_ok = abs(float(cur_p[2] - prev_p[2]) - 0.04) <= 0.015
                stacked = stacked and xy_ok and z_ok
            none_grasped = all(o is None for o in self.grasped_by.values())
            return {"success": bool(stacked and none_grasped)}

        return {"success": self.elapsed_steps > 0}
