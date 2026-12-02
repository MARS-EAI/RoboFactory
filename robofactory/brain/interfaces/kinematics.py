"""SE(3) pose math, Franka Panda forward kinematics, and annotated contact transforms.

All geometry functions are implemented in pure NumPy so RoboChecker can run
both inside ManiSkill/SAPIEN (using live Pinocchio/SAPIEN poses when provided)
and standalone for offline verification or planning without GPU/SAPIEN.

Quaternion convention throughout matches SAPIEN / ManiSkill: ``[qw, qx, qy, qz]``.
Pose convention matches RoboFactory: 7D vector ``[x, y, z, qw, qx, qy, qz]``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# SE(3) & Quaternion Utilities (wxyz convention)
# ---------------------------------------------------------------------------

def quat_to_mat(q: Sequence[float]) -> np.ndarray:
    """Convert quaternion ``[qw, qx, qy, qz]`` to a 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion ``[qw, qx, qy, qz]``."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def euler_xyz_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert intrinsic/extrinsic XYZ Euler angles (radians) to ``[qw, qx, qy, qz]``."""
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def pose7d_to_matrix(pose: Sequence[float]) -> np.ndarray:
    """Convert 7D pose ``[x, y, z, qw, qx, qy, qz]`` to 4x4 SE(3) matrix."""
    p = np.asarray(pose, dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = p[:3]
    T[:3, :3] = quat_to_mat(p[3:7])
    return T


def matrix_to_pose7d(T: np.ndarray) -> np.ndarray:
    """Convert 4x4 SE(3) matrix to 7D pose ``[x, y, z, qw, qx, qy, qz]``."""
    return np.concatenate([T[:3, 3], mat_to_quat(T[:3, :3])])


def angle_between_vectors_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute angle in degrees in ``[0, 180]`` between two 3D vectors."""
    u1 = np.asarray(v1, dtype=np.float64)
    u2 = np.asarray(v2, dtype=np.float64)
    n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_val = float(np.clip(np.dot(u1, u2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


# ---------------------------------------------------------------------------
# Annotated Contact / Target Transforms (exact match to motionplanner.py)
# ---------------------------------------------------------------------------

_ROBOFACTORY_CONVERT_MATRIX = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def compute_world_contact_pose(
    actor_pose: Sequence[float],
    actor_data: Dict[str, Any],
    contact_id: int = 0,
    pre_dis: float = 0.0,
) -> np.ndarray:
    """Compute world-frame 7D grasp pose for an annotated contact point.

    Matches ``PandaArmMotionPlanningSolver.get_grasp_pose_w_labeled_direction``.
    """
    actor_matrix = pose7d_to_matrix(actor_pose)
    local_contact = np.array(actor_data["contact_points_pose"][contact_id], dtype=np.float64)
    scale = np.asarray(actor_data.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    local_contact[:3, 3] *= scale
    global_mat = actor_matrix @ local_contact @ _ROBOFACTORY_CONVERT_MATRIX
    rot = global_mat[:3, :3]
    pos = global_mat[:3, 3] + rot @ np.array([pre_dis, 0.0, 0.0], dtype=np.float64)
    quat = mat_to_quat(rot)
    return np.concatenate([pos, quat])


def compute_world_target_pose(
    actor_pose: Sequence[float],
    actor_data: Dict[str, Any],
    target_id: int = 0,
    pre_dis: float = 0.0,
) -> np.ndarray:
    """Compute world-frame 7D target pose for an annotated target point.

    Matches ``PandaArmMotionPlanningSolver.get_target_pose_w_labeled_direction``.
    """
    actor_matrix = pose7d_to_matrix(actor_pose)
    local_target = np.array(actor_data["target_pose"][target_id], dtype=np.float64)
    scale = np.asarray(actor_data.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    local_target[:3, 3] *= scale
    global_mat = actor_matrix @ local_target @ _ROBOFACTORY_CONVERT_MATRIX
    rot = global_mat[:3, :3]
    pos = global_mat[:3, 3] + rot @ np.array([pre_dis, 0.0, 0.0], dtype=np.float64)
    quat = mat_to_quat(rot)
    return np.concatenate([pos, quat])


# ---------------------------------------------------------------------------
# Franka Emika Panda 7-DoF Forward Kinematics (Modified DH Parameters)
# ---------------------------------------------------------------------------

# Official Franka Emika Panda Modified DH parameters: (a, d, alpha)
_PANDA_MDH: List[Tuple[float, float, float]] = [
    (0.0, 0.333, 0.0),                 # Joint 1
    (0.0, 0.0, -np.pi / 2.0),          # Joint 2
    (0.0, 0.316, np.pi / 2.0),         # Joint 3
    (0.0825, 0.0, np.pi / 2.0),        # Joint 4
    (-0.0825, 0.384, -np.pi / 2.0),    # Joint 5
    (0.0, 0.0, np.pi / 2.0),           # Joint 6
    (0.088, 0.0, np.pi / 2.0),         # Joint 7
]
_PANDA_FLANGE_D = 0.107
_PANDA_HAND_TCP_D = 0.1034


def _mdh_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -sa * d],
            [st * sa, ct * sa, ca, ca * d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def panda_forward_kinematics(
    qpos: Sequence[float],
    base_pose: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world-frame link positions and TCP 4x4 transform for a 7-DoF Franka Panda.

    Args:
        qpos: Joint angles (at least 7 values; gripper joints ignored for arm FK).
        base_pose: Optional 7D robot base pose ``[x, y, z, qw, qx, qy, qz]``.

    Returns:
        link_positions: ``(10, 3)`` world coordinates of base, joints 1..7, flange, and TCP.
        tcp_matrix: ``(4, 4)`` world transform of ``panda_hand_tcp``.
    """
    q = np.asarray(qpos, dtype=np.float64)
    T = pose7d_to_matrix(base_pose) if base_pose is not None else np.eye(4, dtype=np.float64)
    positions = [T[:3, 3].copy()]

    for i, (a, d, alpha) in enumerate(_PANDA_MDH):
        theta = float(q[i]) if i < len(q) else 0.0
        T = T @ _mdh_transform(a, d, alpha, theta)
        positions.append(T[:3, 3].copy())

    # Flange
    T_flange = np.eye(4, dtype=np.float64)
    T_flange[2, 3] = _PANDA_FLANGE_D
    T = T @ T_flange
    positions.append(T[:3, 3].copy())

    # Hand TCP (45-deg offset around Z + finger length)
    c45, s45 = np.cos(-np.pi / 4.0), np.sin(-np.pi / 4.0)
    T_tcp = np.array(
        [
            [c45, -s45, 0.0, 0.0],
            [s45, c45, 0.0, 0.0],
            [0.0, 0.0, 1.0, _PANDA_HAND_TCP_D],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T = T @ T_tcp
    positions.append(T[:3, 3].copy())

    return np.asarray(positions, dtype=np.float64), T


def approximate_arm_skeleton_from_tcp(
    base_pose: Sequence[float],
    tcp_pose: Sequence[float],
) -> np.ndarray:
    """Fast geometric 5-point arm skeleton fallback when only base & TCP poses are known.

    Constructs ``[base, shoulder, elbow, wrist, tcp]`` with a physically plausible
    upward elbow bend so spatial occupancy remains meaningful even without joint angles.
    """
    base = np.asarray(base_pose[:3], dtype=np.float64)
    tcp = np.asarray(tcp_pose[:3], dtype=np.float64)
    shoulder = base + np.array([0.0, 0.0, 0.333])
    wrist = tcp + np.array([0.0, 0.0, 0.12])
    mid = 0.5 * (shoulder + wrist)
    elbow = mid + np.array([0.0, 0.0, 0.18])
    return np.vstack([base, shoulder, elbow, wrist, tcp])


def sample_arm_link_points(
    link_positions: np.ndarray,
    spacing: float = 0.03,
) -> np.ndarray:
    """Densify a polyline of link joint coordinates into 3D points along every link."""
    pts = [link_positions]
    for i in range(len(link_positions) - 1):
        p0 = link_positions[i]
        p1 = link_positions[i + 1]
        dist = float(np.linalg.norm(p1 - p0))
        if dist > spacing:
            n_seg = max(2, int(np.ceil(dist / spacing)))
            alphas = np.linspace(0.0, 1.0, n_seg, endpoint=False)[1:]
            seg = p0[None, :] + alphas[:, None] * (p1 - p0)[None, :]
            pts.append(seg)
    return np.vstack(pts)
