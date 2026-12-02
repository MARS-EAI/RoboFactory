"""Constraint Interface modules implementing Section 4.2 of the RoboFactory paper."""

from .kinematics import (
    approximate_arm_skeleton_from_tcp,
    compute_world_contact_pose,
    compute_world_target_pose,
    euler_xyz_to_quat,
    mat_to_quat,
    panda_forward_kinematics,
    pose7d_to_matrix,
    quat_to_mat,
    sample_arm_link_points,
)
from .logical import (
    resolve_contact_point_id,
    validate_direction,
    validate_height_consistency,
    validate_interaction,
)
from .occupancy import (
    CollisionEvent,
    DynamicOccupancyModel,
    VoxelOccupancyGrid,
    compute_agent_voxels_at_step,
)
from .spatial import validate_spatial_occupancy
from .temporal import compute_scheduled_phases, validate_scheduling

__all__ = [
    "CollisionEvent",
    "DynamicOccupancyModel",
    "VoxelOccupancyGrid",
    "approximate_arm_skeleton_from_tcp",
    "compute_agent_voxels_at_step",
    "compute_scheduled_phases",
    "compute_world_contact_pose",
    "compute_world_target_pose",
    "euler_xyz_to_quat",
    "mat_to_quat",
    "panda_forward_kinematics",
    "pose7d_to_matrix",
    "quat_to_mat",
    "resolve_contact_point_id",
    "sample_arm_link_points",
    "validate_direction",
    "validate_height_consistency",
    "validate_interaction",
    "validate_scheduling",
    "validate_spatial_occupancy",
]
