"""3D Voxel Occupancy Grid and 4D Dynamic Spatio-Temporal Occupancy Modeling.

Implements Section 4.2 (Figure 3b & 3c) of the RoboFactory paper:
- Discrete 3D occupancy grid with configurable voxel size (default 5cm x 5cm x 5cm).
- Construction from robot link/joint trajectories, scene object bounding boxes,
  and optional depth camera observations (hardware depth or depth estimation).
- 4D dynamic occupancy ``(t, ix, iy, iz)`` for multi-agent temporal-spatial
  collision detection and chronological workspace sharing analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .kinematics import (
    approximate_arm_skeleton_from_tcp,
    panda_forward_kinematics,
    quat_to_mat,
    sample_arm_link_points,
)
from ..schema import AgentState, AgentTrajectory, ObjectState, SceneState

VoxelCoord = Tuple[int, int, int]


class VoxelOccupancyGrid:
    """Sparse 3D voxel occupancy grid (default resolution: 5cm x 5cm x 5cm)."""

    def __init__(
        self,
        voxel_size: float = 0.05,
        workspace_min: Tuple[float, float, float] = (-1.5, -1.5, -0.1),
        workspace_max: Tuple[float, float, float] = (1.5, 1.5, 1.5),
    ):
        self.voxel_size = float(voxel_size)
        self.workspace_min = np.asarray(workspace_min, dtype=np.float64)
        self.workspace_max = np.asarray(workspace_max, dtype=np.float64)
        self._voxels_by_label: Dict[str, Set[VoxelCoord]] = {}

    def world_to_voxel(self, points: np.ndarray) -> np.ndarray:
        """Map ``(N, 3)`` world coordinates to integer ``(N, 3)`` voxel indices."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        return np.floor((pts - self.workspace_min[None, :]) / self.voxel_size).astype(np.int64)

    def voxel_to_world(self, voxel: VoxelCoord) -> np.ndarray:
        """Return world-frame center of a voxel coordinate."""
        idx = np.asarray(voxel, dtype=np.float64)
        return self.workspace_min + (idx + 0.5) * self.voxel_size

    def _filter_in_bounds(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        mask = np.all(
            (pts >= self.workspace_min[None, :]) & (pts <= self.workspace_max[None, :]),
            axis=1,
        )
        return pts[mask]

    def add_points(
        self,
        points: np.ndarray,
        label: str = "default",
        dilation_voxels: int = 0,
    ) -> Set[VoxelCoord]:
        """Voxelize 3D world points and store under ``label``."""
        pts = self._filter_in_bounds(points)
        if len(pts) == 0:
            return set()
        idxs = self.world_to_voxel(pts)
        unique_rows = np.unique(idxs, axis=0)
        vox_set: Set[VoxelCoord] = set()
        if dilation_voxels <= 0:
            for r in unique_rows:
                vox_set.add((int(r[0]), int(r[1]), int(r[2])))
        else:
            offsets = range(-dilation_voxels, dilation_voxels + 1)
            for r in unique_rows:
                ix, iy, iz = int(r[0]), int(r[1]), int(r[2])
                for dx in offsets:
                    for dy in offsets:
                        for dz in offsets:
                            vox_set.add((ix + dx, iy + dy, iz + dz))
        self._voxels_by_label.setdefault(label, set()).update(vox_set)
        return vox_set

    def add_box(
        self,
        center: Sequence[float],
        half_extents: Sequence[float],
        quat: Optional[Sequence[float]] = None,
        label: str = "object",
    ) -> Set[VoxelCoord]:
        """Voxelize an oriented or axis-aligned 3D bounding box."""
        c = np.asarray(center, dtype=np.float64)
        he = np.asarray(half_extents, dtype=np.float64)
        step = max(self.voxel_size * 0.5, 0.01)
        axes = [
            np.arange(-he[i], he[i] + 1e-9, step) if he[i] > 1e-6 else np.array([0.0])
            for i in range(3)
        ]
        gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        local_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
        if quat is not None:
            R = quat_to_mat(quat)
            world_pts = (local_pts @ R.T) + c[None, :]
        else:
            world_pts = local_pts + c[None, :]
        return self.add_points(world_pts, label=label)

    def add_depth_image(
        self,
        depth: np.ndarray,
        intrinsic: np.ndarray,
        cam2world: np.ndarray,
        label: str = "depth_scene",
        stride: int = 4,
        min_depth: float = 0.05,
        max_depth: float = 3.0,
    ) -> Set[VoxelCoord]:
        """Unproject a depth map (meters) into the 3D voxel occupancy grid."""
        d = np.asarray(depth, dtype=np.float64)
        if d.ndim == 3:
            d = d[..., 0]
        h, w = d.shape
        v_idx, u_idx = np.mgrid[0:h:stride, 0:w:stride]
        z = d[0:h:stride, 0:w:stride]
        valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
        if not np.any(valid):
            return set()
        u = u_idx[valid].astype(np.float64)
        v = v_idx[valid].astype(np.float64)
        zv = z[valid]

        K = np.asarray(intrinsic, dtype=np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        x_cam = (u - cx) * zv / fx
        y_cam = (v - cy) * zv / fy
        pts_cam = np.stack([x_cam, y_cam, zv, np.ones_like(zv)], axis=-1)
        T = np.asarray(cam2world, dtype=np.float64)
        pts_world = (pts_cam @ T.T)[:, :3]
        return self.add_points(pts_world, label=label)

    def get_voxels(self, label: Optional[str] = None) -> Set[VoxelCoord]:
        if label is not None:
            return set(self._voxels_by_label.get(label, set()))
        merged: Set[VoxelCoord] = set()
        for vset in self._voxels_by_label.values():
            merged.update(vset)
        return merged

    def labels(self) -> List[str]:
        return list(self._voxels_by_label.keys())

    def overlap(self, label_a: str, label_b: str) -> Set[VoxelCoord]:
        return self._voxels_by_label.get(label_a, set()) & self._voxels_by_label.get(label_b, set())

    def overlap_with_grid(
        self, other: "VoxelOccupancyGrid", label_self: Optional[str] = None, label_other: Optional[str] = None
    ) -> Set[VoxelCoord]:
        return self.get_voxels(label_self) & other.get_voxels(label_other)


def compute_agent_voxels_at_step(
    agent_state: AgentState,
    traj: Optional[AgentTrajectory],
    global_t: int,
    grid: VoxelOccupancyGrid,
    link_spacing: float = 0.03,
    dilation_voxels: int = 0,
    ignore_base_height: float = 0.08,
) -> Set[VoxelCoord]:
    """Compute occupied 3D voxels for a single agent at global timestep ``global_t``."""
    if traj is not None and traj.num_steps > 0:
        local_idx = int(np.clip(global_t - traj.start_step, 0, traj.num_steps - 1))
        if traj.link_positions is not None and len(traj.link_positions) > local_idx:
            link_pos = traj.link_positions[local_idx]
        elif traj.qpos_seq.shape[1] >= 7 and np.any(np.abs(traj.qpos_seq[local_idx, :7]) > 1e-8):
            link_pos, _ = panda_forward_kinematics(traj.qpos_seq[local_idx], agent_state.base_pose)
        else:
            link_pos = approximate_arm_skeleton_from_tcp(
                agent_state.base_pose, traj.tcp_poses[local_idx]
            )
    else:
        if len(agent_state.qpos) >= 7 and np.any(np.abs(agent_state.qpos[:7]) > 1e-8):
            link_pos, _ = panda_forward_kinematics(agent_state.qpos, agent_state.base_pose)
        else:
            link_pos = approximate_arm_skeleton_from_tcp(
                agent_state.base_pose, agent_state.tcp_pose
            )

    dense_pts = sample_arm_link_points(link_pos, spacing=link_spacing)
    # Exclude pedestal base resting on the table to avoid spurious table-contact hits
    base_z = float(agent_state.base_pose[2])
    arm_pts = dense_pts[dense_pts[:, 2] >= base_z + ignore_base_height]
    if len(arm_pts) == 0:
        arm_pts = dense_pts
    tmp = VoxelOccupancyGrid(grid.voxel_size, tuple(grid.workspace_min), tuple(grid.workspace_max))
    return tmp.add_points(arm_pts, label="arm", dilation_voxels=dilation_voxels)


@dataclass
class CollisionEvent:
    """Detected spatial or spatio-temporal voxel collision."""

    timestep: int
    entity_a: str
    entity_b: str
    voxels: List[VoxelCoord]
    world_center: np.ndarray


class DynamicOccupancyModel:
    """4D dynamic spatio-temporal occupancy ``(t, agent_id) -> Set[VoxelCoord]``."""

    def __init__(
        self,
        voxel_size: float = 0.05,
        workspace_min: Tuple[float, float, float] = (-1.5, -1.5, -0.1),
        workspace_max: Tuple[float, float, float] = (1.5, 1.5, 1.5),
    ):
        self.grid = VoxelOccupancyGrid(voxel_size, workspace_min, workspace_max)
        # occupancy[t][agent_id] = Set[VoxelCoord]
        self.occupancy: Dict[int, Dict[int, Set[VoxelCoord]]] = {}
        self.static_obstacles: Dict[str, Set[VoxelCoord]] = {}
        self.timesteps: List[int] = []

    @classmethod
    def from_trajectories(
        cls,
        scene_state: SceneState,
        trajectories: Dict[int, AgentTrajectory],
        voxel_size: float = 0.05,
        workspace_min: Tuple[float, float, float] = (-1.5, -1.5, -0.1),
        workspace_max: Tuple[float, float, float] = (1.5, 1.5, 1.5),
        link_spacing: float = 0.03,
        dilation_voxels: int = 0,
        step_stride: int = 1,
    ) -> "DynamicOccupancyModel":
        """Build 4D dynamic occupancy from multi-agent planned trajectories + scene state."""
        model = cls(voxel_size=voxel_size, workspace_min=workspace_min, workspace_max=workspace_max)

        # 1. Static / scene objects (and optional depth point cloud)
        for obj_name, obj in scene_state.objects.items():
            tmp = VoxelOccupancyGrid(voxel_size, workspace_min, workspace_max)
            voxels = tmp.add_box(obj.pose[:3], obj.half_extents, obj.pose[3:7], label=obj_name)
            model.static_obstacles[obj_name] = voxels

        if scene_state.point_cloud is not None and len(scene_state.point_cloud) > 0:
            tmp = VoxelOccupancyGrid(voxel_size, workspace_min, workspace_max)
            model.static_obstacles["scene_point_cloud"] = tmp.add_points(
                scene_state.point_cloud, label="scene_point_cloud"
            )
        elif scene_state.depth_images and scene_state.camera_params:
            tmp = VoxelOccupancyGrid(voxel_size, workspace_min, workspace_max)
            for cam_name, depth in scene_state.depth_images.items():
                params = scene_state.camera_params.get(cam_name)
                if params and "intrinsic" in params and "cam2world" in params:
                    tmp.add_depth_image(
                        depth,
                        params["intrinsic"],
                        params["cam2world"],
                        label="depth_scene",
                    )
            if tmp.get_voxels("depth_scene"):
                model.static_obstacles["depth_scene"] = tmp.get_voxels("depth_scene")

        # 2. Per-timestep multi-agent voxel occupancy
        max_step = max((t.end_step for t in trajectories.values()), default=1)
        max_step = max(max_step, 1)
        stride = max(1, int(step_stride))
        steps = list(range(0, max_step, stride))
        if (max_step - 1) not in steps:
            steps.append(max_step - 1)
        model.timesteps = steps

        for t in steps:
            model.occupancy[t] = {}
            for aid, agent_state in scene_state.agents.items():
                traj = trajectories.get(aid)
                model.occupancy[t][aid] = compute_agent_voxels_at_step(
                    agent_state=agent_state,
                    traj=traj,
                    global_t=t,
                    grid=model.grid,
                    link_spacing=link_spacing,
                    dilation_voxels=dilation_voxels,
                )
        return model

    def union_voxels(self, agent_id: int) -> Set[VoxelCoord]:
        """All 3D voxels swept by ``agent_id`` across the entire timeline."""
        swept: Set[VoxelCoord] = set()
        for t in self.timesteps:
            swept.update(self.occupancy[t].get(agent_id, set()))
        return swept

    def detect_agent_pair_collisions(
        self,
        agent_a: int,
        agent_b: int,
        timestep_range: Optional[Tuple[int, int]] = None,
    ) -> List[CollisionEvent]:
        """Find all timesteps where ``agent_a`` and ``agent_b`` occupy overlapping 3D voxels."""
        events: List[CollisionEvent] = []
        for t in self.timesteps:
            if timestep_range is not None and not (timestep_range[0] <= t < timestep_range[1]):
                continue
            va = self.occupancy[t].get(agent_a, set())
            vb = self.occupancy[t].get(agent_b, set())
            inter = va & vb
            if inter:
                vox_list = sorted(inter)
                world_pts = np.array([self.grid.voxel_to_world(v) for v in vox_list])
                events.append(
                    CollisionEvent(
                        timestep=t,
                        entity_a=f"Agent_{agent_a + 1}",
                        entity_b=f"Agent_{agent_b + 1}",
                        voxels=vox_list,
                        world_center=world_pts.mean(axis=0),
                    )
                )
        return events

    def shared_zone_intervals(
        self,
        agent_a: int,
        agent_b: int,
    ) -> Tuple[Set[VoxelCoord], List[int], List[int]]:
        """Find spatial voxels visited by BOTH agents (across any times) and their occupancy timesteps."""
        shared = self.union_voxels(agent_a) & self.union_voxels(agent_b)
        if not shared:
            return set(), [], []
        times_a = [t for t in self.timesteps if self.occupancy[t].get(agent_a, set()) & shared]
        times_b = [t for t in self.timesteps if self.occupancy[t].get(agent_b, set()) & shared]
        return shared, times_a, times_b
