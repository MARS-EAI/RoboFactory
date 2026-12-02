"""Unit tests for the 4 Compositional Constraint Interfaces, Kinematics, and 3D/4D Occupancy."""

from __future__ import annotations

import json
import os.path as osp
import unittest

import numpy as np

from robofactory.brain.interfaces import (
    DynamicOccupancyModel,
    VoxelOccupancyGrid,
    compute_scheduled_phases,
    compute_world_contact_pose,
    panda_forward_kinematics,
    validate_direction,
    validate_height_consistency,
    validate_interaction,
    validate_scheduling,
    validate_spatial_occupancy,
)
from robofactory.brain.schema import (
    AgentState,
    AgentTrajectory,
    ConstraintConfig,
    ObjectState,
    SceneState,
    TemporalConstraint,
)


def _make_simple_scene() -> SceneState:
    repo_root = osp.abspath(osp.join(osp.dirname(__file__), ".."))
    meat_ann_path = osp.join(repo_root, "meat_annotated", "model_data.json")
    if osp.exists(meat_ann_path):
        with open(meat_ann_path, "r", encoding="utf-8") as f:
            meat_ann = json.load(f)
    else:
        meat_ann = {
            "scale": [0.08, 0.4, 0.08],
            "extents": [1.05, 0.094, 0.864],
            "contact_points_pose": [
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 1.0, 0.0, 0.35],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ],
            "contact_points_discription": ["Grasping the side of the meat."],
            "target_pose": [np.eye(4).tolist()],
        }

    q_init = np.array([0.0, 0.3927, 0.0, -1.9635, 0.0, 2.3562, 0.7854, 0.04, 0.04])
    b0 = np.array([0.0, -0.75, 0.0, 0.7071, 0.0, 0.0, 0.7071])
    b1 = np.array([0.0, 0.75, 0.0, 0.7071, 0.0, 0.0, -0.7071])
    _, T0 = panda_forward_kinematics(q_init, b0)
    _, T1 = panda_forward_kinematics(q_init, b1)

    return SceneState(
        task_name="UnitTest",
        task_instruction="Test compositional constraint interfaces.",
        agents={
            0: AgentState(0, b0, q_init, np.concatenate([T0[:3, 3], [0.0, 1.0, 0.0, 0.0]])),
            1: AgentState(1, b1, q_init, np.concatenate([T1[:3, 3], [0.0, 1.0, 0.0, 0.0]])),
        },
        objects={
            "meat": ObjectState(
                name="meat",
                pose=np.array([0.1, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0]),
                half_extents=np.array([0.05, 0.03, 0.03]),
                annotation=meat_ann,
            ),
            "obstacle": ObjectState(
                name="obstacle",
                pose=np.array([0.0, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0]),
                half_extents=np.array([0.06, 0.06, 0.06]),
                is_static=True,
            ),
        },
    )


def _linear_traj(agent_id: int, p_start, p_end, quat=(0.0, 1.0, 0.0, 0.0), start_step=0, n_steps=20, obj=None) -> AgentTrajectory:
    ps = np.linspace(np.asarray(p_start, dtype=float), np.asarray(p_end, dtype=float), n_steps)
    qs = np.tile(np.asarray(quat, dtype=float), (n_steps, 1))
    tcp = np.hstack([ps, qs])
    return AgentTrajectory(
        agent_id=agent_id,
        qpos_seq=np.zeros((n_steps, 7)),
        tcp_poses=tcp,
        start_step=start_step,
        end_step=start_step + n_steps,
        target_object=obj,
    )


class TestConstraintInterfaces(unittest.TestCase):
    def test_panda_forward_kinematics_height_and_shape(self):
        q = np.array([0.0, 0.3927, 0.0, -1.9635, 0.0, 2.3562, 0.7854])
        links, T = panda_forward_kinematics(q, [0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(links.shape, (10, 3))
        self.assertEqual(T.shape, (4, 4))
        # TCP should be in front (+x) and above table (+z)
        self.assertGreater(T[0, 3], 0.2)
        self.assertGreater(T[2, 3], 0.1)

    def test_voxel_grid_5cm_and_depth_unprojection(self):
        grid = VoxelOccupancyGrid(voxel_size=0.05)
        v1 = grid.add_points(np.array([[0.01, 0.01, 0.11], [0.02, 0.02, 0.12]]), label="a")
        v2 = grid.add_points(np.array([[0.03, 0.03, 0.13]]), label="b")
        # Both fall into the exact same 5cm voxel
        self.assertEqual(len(v1), 1)
        self.assertEqual(len(grid.overlap("a", "b")), 1)

        # Synthetic depth image unprojection
        depth = np.full((16, 16), 0.5, dtype=np.float64)
        K = np.array([[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]])
        cam2world = np.eye(4)
        cam2world[:3, 3] = [0.0, 0.0, 0.2]
        v_depth = grid.add_depth_image(depth, K, cam2world, label="depth", stride=2)
        self.assertGreater(len(v_depth), 0)

    def test_validate_interaction_real_meat_annotation(self):
        scene = _make_simple_scene()
        cfg = ConstraintConfig()
        expected = compute_world_contact_pose(scene.objects["meat"].pose, scene.objects["meat"].annotation, contact_id=0)

        # Valid trajectory reaching exact contact point 0
        good = {0: _linear_traj(0, [0.1, -0.3, 0.25], expected[:3], quat=expected[3:7], obj="meat")}
        res_ok = validate_interaction(0, "meat", 0, scene, good, cfg)
        self.assertTrue(res_ok.passed, res_ok.reason)

        # Invalid trajectory missing contact point by 20cm
        bad_pos = expected[:3] + np.array([0.20, 0.0, 0.0])
        bad = {0: _linear_traj(0, [0.1, -0.3, 0.25], bad_pos, quat=expected[3:7], obj="meat")}
        res_bad = validate_interaction(0, "meat", 0, scene, bad, cfg)
        self.assertFalse(res_bad.passed)
        self.assertIn("Contact point mismatch", res_bad.reason)

    def test_validate_direction_pass_and_fail(self):
        scene = _make_simple_scene()
        cfg = ConstraintConfig()
        # Top-down gripper orientation: quat [0, 1, 0, 0] -> +Z points along world -Z
        good = {0: _linear_traj(0, [0.1, -0.3, 0.25], [0.1, 0.0, 0.05], quat=(0.0, 1.0, 0.0, 0.0))}
        res_ok = validate_direction(0, "meat", "top_down", scene, good, cfg)
        self.assertTrue(res_ok.passed, res_ok.reason)

        # Upside-down gripper: quat [1, 0, 0, 0] -> +Z points along world +Z (180 deg error)
        bad = {0: _linear_traj(0, [0.1, -0.3, 0.25], [0.1, 0.0, 0.05], quat=(1.0, 0.0, 0.0, 0.0))}
        res_bad = validate_direction(0, "meat", "top_down", scene, bad, cfg)
        self.assertFalse(res_bad.passed)
        self.assertIn("orientation violation", res_bad.reason.lower())

    def test_validate_height_consistency(self):
        cfg = ConstraintConfig(height_consistency_tolerance=0.04)
        # Synchronized lift
        t0 = _linear_traj(0, [0.0, -0.2, 0.10], [0.0, -0.2, 0.30], start_step=0, n_steps=20)
        t1 = _linear_traj(1, [0.0, 0.2, 0.10], [0.0, 0.2, 0.30], start_step=0, n_steps=20)
        self.assertTrue(validate_height_consistency([0, 1], {0: t0, 1: t1}, cfg).passed)

        # Unbalanced lift (15cm delta)
        t1_bad = _linear_traj(1, [0.0, 0.2, 0.10], [0.0, 0.2, 0.45], start_step=0, n_steps=20)
        res = validate_height_consistency([0, 1], {0: t0, 1: t1_bad}, cfg)
        self.assertFalse(res.passed)

    def test_validate_spatial_occupancy_collision_and_clear(self):
        scene = _make_simple_scene()
        cfg = ConstraintConfig(voxel_size=0.05)

        # Collision: both arms converge to [0, 0, 0.25] simultaneously
        t0_col = _linear_traj(0, [0.0, -0.35, 0.25], [0.0, 0.0, 0.25], start_step=0, n_steps=20)
        t1_col = _linear_traj(1, [0.0, 0.35, 0.25], [0.0, 0.0, 0.25], start_step=0, n_steps=20)
        res_col = validate_spatial_occupancy([0, 1], scene, {0: t0_col, 1: t1_col}, cfg)
        self.assertFalse(res_col.passed)
        self.assertIn("Collision between Agent_1 and Agent_2", res_col.reason)

        # Clear: arms stay on their own sides
        t0_ok = _linear_traj(0, [0.0, -0.40, 0.25], [0.0, -0.25, 0.25], start_step=0, n_steps=20)
        t1_ok = _linear_traj(1, [0.0, 0.40, 0.25], [0.0, 0.25, 0.25], start_step=0, n_steps=20)
        res_ok = validate_spatial_occupancy([0, 1], scene, {0: t0_ok, 1: t1_ok}, cfg)
        self.assertTrue(res_ok.passed, res_ok.reason)

        # Restricted zone check
        res_rz = validate_spatial_occupancy(
            [0],
            scene,
            {0: t0_ok, 1: t1_ok},
            cfg,
            restricted_zone=((-0.1, -0.45, 0.15), (0.1, -0.20, 0.35)),
        )
        self.assertFalse(res_rz.passed)
        self.assertIn("restricted zone", res_rz.reason)

    def test_validate_scheduling_all_three_modes(self):
        scene = _make_simple_scene()
        cfg = ConstraintConfig()

        # 1. Sequential
        t0 = _linear_traj(0, [0.0, -0.3, 0.25], [0.0, -0.1, 0.25], start_step=0, n_steps=20)
        t1_after = _linear_traj(1, [0.0, 0.3, 0.25], [0.0, 0.1, 0.25], start_step=20, n_steps=20)
        t1_early = _linear_traj(1, [0.0, 0.3, 0.25], [0.0, 0.1, 0.25], start_step=5, n_steps=20)
        self.assertTrue(validate_scheduling([0, 1], "Sequential", scene, {0: t0, 1: t1_after}, cfg).passed)
        self.assertFalse(validate_scheduling([0, 1], "Sequential", scene, {0: t0, 1: t1_early}, cfg).passed)

        # 2. Simultaneous
        t1_sync = _linear_traj(1, [0.0, 0.3, 0.25], [0.0, 0.1, 0.25], start_step=0, n_steps=20)
        self.assertTrue(validate_scheduling([0, 1], "Simultaneous", scene, {0: t0, 1: t1_sync}, cfg).passed)
        self.assertFalse(validate_scheduling([0, 1], "Simultaneous", scene, {0: t0, 1: t1_after}, cfg).passed)

        # 3. ChronologicalSharing (Agent 0 enters center then retreats; Agent 1 enters center later)
        p_center = np.array([0.0, 0.0, 0.25])
        p0_home = np.array([0.0, -0.4, 0.25])
        p1_home = np.array([0.0, 0.4, 0.25])
        # Agent 0 visits center at steps 0..10 and retreats to home at 10..20
        tcp0 = np.vstack([
            np.hstack([np.linspace(p0_home, p_center, 10), np.tile([0, 1, 0, 0], (10, 1))]),
            np.hstack([np.linspace(p_center, p0_home, 10), np.tile([0, 1, 0, 0], (10, 1))]),
        ])
        t0_share = AgentTrajectory(0, np.zeros((20, 7)), tcp0, start_step=0, end_step=20)
        t1_share_ok = _linear_traj(1, p1_home, p_center, start_step=25, n_steps=20)
        self.assertTrue(
            validate_scheduling([0, 1], "ChronologicalSharing", scene, {0: t0_share, 1: t1_share_ok}, cfg).passed
        )
        t1_share_bad = _linear_traj(1, p1_home, p_center, start_step=0, n_steps=10)
        self.assertFalse(
            validate_scheduling([0, 1], "ChronologicalSharing", scene, {0: t0_share, 1: t1_share_bad}, cfg).passed
        )

    def test_compute_scheduled_phases_dag(self):
        # Agents 0,1,2 simultaneous; Agent 3 must run after Agent 0
        tcs = [
            TemporalConstraint([0, 1, 2], "Simultaneous", "0,1,2 together"),
            TemporalConstraint([0, 3], "Sequential", "3 after 0"),
        ]
        phases = compute_scheduled_phases([0, 1, 2, 3], tcs)
        self.assertEqual(phases, [[0, 1, 2], [3]])


if __name__ == "__main__":
    unittest.main()
