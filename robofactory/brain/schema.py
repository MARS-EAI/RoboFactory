"""Core data schemas for RoboBrain, RoboChecker, and Compositional Constraints.

Provides strongly typed, JSON-serializable dataclasses bridging:
- Paper-level 1-indexed agent labels (``Agent_1``..``Agent_N``) and
  RoboFactory/ManiSkill 0-indexed IDs (``0``..``N-1`` / ``panda-0``).
- Compositional Constraints: Logical (C_l), Spatial (C_s), Temporal (C_t).
- Multi-agent planned trajectories and execution schedules.
- RoboChecker CheckCode programs (VI, VD, VSO, VS) and structured violation feedback.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Agent ID Normalization
# ---------------------------------------------------------------------------

def normalize_agent_id(agent: Union[int, str], one_indexed_names: bool = True) -> int:
    """Convert various agent representations to a 0-based integer index.

    Accepted formats:
      - ``0``, ``1``, ... (int, already 0-based)
      - ``"panda-0"``, ``"panda_0"``, ``"robot_0"`` (0-based simulator UIDs)
      - ``"Agent_1"``, ``"Agent1"``, ``"agent_1"``, ``"a1"`` (1-based paper names
        when ``one_indexed_names=True``, or 0-based if ``Agent_0`` is explicitly used)
    """
    if isinstance(agent, (int, np.integer)):
        if int(agent) < 0:
            raise ValueError(f"Agent index must be non-negative, got {agent}")
        return int(agent)

    if not isinstance(agent, str):
        raise TypeError(f"Unsupported agent identifier type: {type(agent)}")

    s = agent.strip()
    # Explicit 0-based simulator UIDs: panda-0, panda_0, robot-0, robot_0
    m = re.fullmatch(r"(?:panda|robot)[-_]?(\d+)", s, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))

    # Paper-style names: Agent_1, Agent1, agent-1, a1
    m = re.fullmatch(r"(?:agent|a)[-_]?(\d+)", s, flags=re.IGNORECASE)
    if m:
        num = int(m.group(1))
        if num == 0:
            return 0
        return num - 1 if one_indexed_names else num

    # Bare numeric string
    if s.isdigit():
        return int(s)

    raise ValueError(f"Cannot parse agent identifier: {agent!r}")


def format_agent_name(agent_idx: int, one_indexed: bool = True) -> str:
    """Format a 0-based agent index as ``Agent_1`` (paper convention) or ``Agent_0``."""
    return f"Agent_{agent_idx + 1 if one_indexed else agent_idx}"


def format_robot_uid(agent_idx: int) -> str:
    """Format a 0-based agent index as ManiSkill UID ``panda-0``."""
    return f"panda-{agent_idx}"


# ---------------------------------------------------------------------------
# Constraint Configuration & Ablation Toggles
# ---------------------------------------------------------------------------

@dataclass
class ConstraintConfig:
    """Configuration and ablation switches for Compositional Constraints.

    Set ``enable_logical``, ``enable_spatial``, ``enable_temporal`` to reproduce
    the ablation studies in Table 4 & Table 5 of the RoboFactory paper.
    """

    enable_logical: bool = True
    enable_spatial: bool = True
    enable_temporal: bool = True

    # Logical interface tolerances
    contact_pos_tolerance: float = 0.045       # meters (4.5 cm)
    direction_angle_tolerance_deg: float = 30.0  # degrees
    height_consistency_tolerance: float = 0.04  # meters

    # Spatial 3D occupancy interface (paper Sec 4.2: 5cm x 5cm x 5cm voxel)
    voxel_size: float = 0.05                   # meters
    collision_margin: float = 0.0              # extra voxel dilation radius (in voxels)
    link_sample_spacing: float = 0.03          # sample points along each robot link
    workspace_min: Tuple[float, float, float] = (-1.5, -1.5, -0.1)
    workspace_max: Tuple[float, float, float] = (1.5, 1.5, 1.5)
    check_step_stride: int = 1                 # subsample trajectory steps for speed

    # Temporal dynamic occupancy & scheduling tolerances
    sync_start_tolerance: int = 5              # steps allowed between simultaneous starts
    sync_duration_ratio_tol: float = 0.35      # max relative duration mismatch
    sync_height_tolerance: float = 0.05        # meters during synchronized lift
    temporal_buffer_steps: int = 3             # minimum step separation for chronological sharing

    # Replanning loop settings
    max_replan_attempts: int = 3


# ---------------------------------------------------------------------------
# Compositional Constraints (Paper Sec 3 & Appendix A)
# ---------------------------------------------------------------------------

class ConstraintCategory(str, Enum):
    LOGICAL = "Logical"
    SPATIAL = "Spatial"
    TEMPORAL = "Temporal"


@dataclass
class LogicalConstraint:
    """C_l: Valid interaction rules (contact point, direction, coordination logic)."""

    agents: List[int]
    description: str
    target_object: Optional[str] = None
    contact_point: Optional[Union[str, int]] = None
    required_orientation: Optional[str] = None
    constraint_subtype: str = "interaction"  # "interaction" | "direction" | "height_consistency" | "custom"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Agents": [format_agent_name(a) for a in self.agents],
            "Constraint": self.description,
            "target_object": self.target_object,
            "contact_point": self.contact_point,
            "required_orientation": self.required_orientation,
            "subtype": self.constraint_subtype,
        }


@dataclass
class SpatialConstraint:
    """C_s: Physical / geometric boundaries and collision avoidance."""

    agents: List[int]
    description: str
    avoid_agents: Optional[List[int]] = None   # None means all other agents
    avoid_objects: Optional[List[str]] = None
    restricted_zone: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Agents": [format_agent_name(a) for a in self.agents],
            "Constraint": self.description,
            "avoid_agents": (
                [format_agent_name(a) for a in self.avoid_agents]
                if self.avoid_agents is not None
                else "all_others"
            ),
            "avoid_objects": self.avoid_objects,
            "restricted_zone": self.restricted_zone,
        }


@dataclass
class TemporalConstraint:
    """C_t: Timing, ordering, synchronization, and chronological space sharing."""

    agents: List[int]
    dependency_type: str  # "Sequential" | "Simultaneous" | "ChronologicalSharing"
    description: str
    sync_height: bool = False  # e.g., lifting a barrier or camera horizontally together

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Agents": [format_agent_name(a) for a in self.agents],
            "DependencyType": self.dependency_type,
            "Constraint": self.description,
            "sync_height": self.sync_height,
        }


@dataclass
class CompositionalConstraints:
    """C = {C_l, C_s, C_t}."""

    logical: List[LogicalConstraint] = field(default_factory=list)
    spatial: List[SpatialConstraint] = field(default_factory=list)
    temporal: List[TemporalConstraint] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Logical": [c.to_dict() for c in self.logical],
            "Spatial": [c.to_dict() for c in self.spatial],
            "Temporal": [c.to_dict() for c in self.temporal],
        }

    def is_empty(self) -> bool:
        return not (self.logical or self.spatial or self.temporal)

    @classmethod
    def from_paper_json(cls, data: Dict[str, Any]) -> "CompositionalConstraints":
        """Parse constraints from the paper Appendix A JSON structure."""
        logical: List[LogicalConstraint] = []
        spatial: List[SpatialConstraint] = []
        temporal: List[TemporalConstraint] = []

        def _parse_agents(item: Dict[str, Any]) -> List[int]:
            if "Agents" in item and item["Agents"] is not None:
                raw = item["Agents"]
                return [normalize_agent_id(a) for a in (raw if isinstance(raw, list) else [raw])]
            if "Agent" in item and item["Agent"] is not None:
                return [normalize_agent_id(item["Agent"])]
            if "agents" in item and item["agents"] is not None:
                raw = item["agents"]
                return [normalize_agent_id(a) for a in (raw if isinstance(raw, list) else [raw])]
            if "agent" in item and item["agent"] is not None:
                return [normalize_agent_id(item["agent"])]
            return []

        for item in data.get("Logical", data.get("logical", [])) or []:
            desc = item.get("Constraint", item.get("description", ""))
            cp = item.get("contact_point")
            ori = item.get("required_orientation", item.get("orientation"))
            subtype = item.get("subtype")
            if not subtype:
                low_desc = desc.lower()
                if any(k in low_desc for k in ("height", "horizontal", "level")) and len(_parse_agents(item)) >= 2:
                    subtype = "height_consistency"
                elif ori is not None and cp is None:
                    subtype = "direction"
                elif cp is not None and ori is None:
                    subtype = "interaction"
                else:
                    subtype = "auto"
            logical.append(
                LogicalConstraint(
                    agents=_parse_agents(item),
                    description=desc,
                    target_object=item.get("target_object", item.get("object")),
                    contact_point=cp,
                    required_orientation=ori,
                    constraint_subtype=subtype,
                )
            )

        for item in data.get("Spatial", data.get("spatial", [])) or []:
            desc = item.get("Constraint", item.get("description", ""))
            avoid_raw = item.get("avoid_agents")
            avoid_agents = None
            if isinstance(avoid_raw, list):
                avoid_agents = [normalize_agent_id(a) for a in avoid_raw]
            rz = item.get("restricted_zone")
            if isinstance(rz, list) and len(rz) == 2:
                rz = (tuple(float(x) for x in rz[0]), tuple(float(x) for x in rz[1]))
            spatial.append(
                SpatialConstraint(
                    agents=_parse_agents(item),
                    description=desc,
                    avoid_agents=avoid_agents,
                    avoid_objects=item.get("avoid_objects"),
                    restricted_zone=rz,
                )
            )

        for item in data.get("Temporal", data.get("temporal", [])) or []:
            desc = item.get("Constraint", item.get("description", ""))
            dep = item.get("DependencyType", item.get("dependency_type", ""))
            if not dep:
                low = desc.lower()
                if any(k in low for k in ("simultaneous", "same time", "together", "synchronized", "synchronously")):
                    dep = "Simultaneous"
                elif any(k in low for k in ("chronological", "share the same space", "different time")):
                    dep = "ChronologicalSharing"
                else:
                    dep = "Sequential"
            sync_h = bool(item.get("sync_height", "height" in desc.lower() or "horizontal" in desc.lower()))
            temporal.append(
                TemporalConstraint(
                    agents=_parse_agents(item),
                    dependency_type=dep,
                    description=desc,
                    sync_height=sync_h,
                )
            )

        return cls(logical=logical, spatial=spatial, temporal=temporal)


# ---------------------------------------------------------------------------
# Subgoals & Motion Primitive Calls
# ---------------------------------------------------------------------------

@dataclass
class PrimitiveAction:
    """A single motion primitive call generated by RoboBrain for an agent."""

    primitive: str  # e.g. "move_to_contact", "move_relative", "close_gripper", "open_gripper", "wait"
    agent_id: int
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primitive": self.primitive,
            "agent_id": self.agent_id,
            "params": self.params,
        }


@dataclass
class AgentSubgoal:
    """Per-agent subgoal description and ordered motion primitive sequence."""

    agent_id: int
    description: str
    actions: List[PrimitiveAction] = field(default_factory=list)
    phase: int = 0  # Execution phase index (agents in same phase run simultaneously)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": format_agent_name(self.agent_id),
            "description": self.description,
            "phase": self.phase,
            "actions": [a.to_dict() for a in self.actions],
        }


@dataclass
class SubgoalPlan:
    """Output of one RoboBrain planning step: G^next + Compositional Constraints C."""

    step_index: int
    subgoals: Dict[int, AgentSubgoal]
    constraints: CompositionalConstraints
    done: bool = False
    reasoning: str = ""
    raw_response: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "done": self.done,
            "reasoning": self.reasoning,
            "Subgoals": {
                format_agent_name(aid): sg.to_dict()
                for aid, sg in sorted(self.subgoals.items())
            },
            "Constraints": self.constraints.to_dict(),
        }


# ---------------------------------------------------------------------------
# Planned Trajectories
# ---------------------------------------------------------------------------

@dataclass
class AgentTrajectory:
    """Planned trajectory for a single agent across one subgoal phase/step.

    Attributes:
        agent_id: 0-based agent index.
        qpos_seq: Joint configurations of shape ``(T, 7)`` or ``(T, 9)``.
        tcp_poses: End-effector poses ``(T, 7)`` in world frame ``[x, y, z, qw, qx, qy, qz]``.
        gripper_seq: Gripper commands ``(T,)`` in ``[-1, 1]`` (``1``=open, ``-1``=closed).
        start_step: Global timeline step when this agent starts moving.
        end_step: Global timeline step when this agent finishes (exclusive).
        is_idle: True if the agent intentionally stays still during this subgoal.
        target_object: Optional name of object being interacted with.
        target_contact: Optional contact ID or semantic label used to generate this trajectory.
        target_pose: Optional final 7D target pose ``[x, y, z, qw, qx, qy, qz]``.
        action_type: High-level semantic action tag (e.g., ``"move"``, ``"grasp"``, ``"lift"``, ``"release"``, ``"wait"``).
        link_positions: Optional precomputed 3D link positions ``(T, num_links, 3)`` in world frame.
    """

    agent_id: int
    qpos_seq: np.ndarray
    tcp_poses: np.ndarray
    gripper_seq: Optional[np.ndarray] = None
    start_step: int = 0
    end_step: int = 0
    is_idle: bool = False
    target_object: Optional[str] = None
    target_contact: Optional[Union[str, int]] = None
    target_pose: Optional[np.ndarray] = None
    action_type: str = "move"
    link_positions: Optional[np.ndarray] = None
    raw_plan_results: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.qpos_seq = np.asarray(self.qpos_seq, dtype=np.float64)
        self.tcp_poses = np.asarray(self.tcp_poses, dtype=np.float64)
        if self.end_step == 0 and len(self.qpos_seq) > 0:
            self.end_step = self.start_step + len(self.qpos_seq)
        if self.gripper_seq is None:
            self.gripper_seq = np.ones(len(self.qpos_seq), dtype=np.float64)
        else:
            self.gripper_seq = np.asarray(self.gripper_seq, dtype=np.float64)
        if self.target_pose is None and len(self.tcp_poses) > 0:
            self.target_pose = self.tcp_poses[-1].copy()

    @property
    def num_steps(self) -> int:
        return int(len(self.qpos_seq))

    def pose_at_global_step(self, t: int) -> np.ndarray:
        """Return 7D TCP pose at global timeline step ``t`` (clamped to endpoints)."""
        if len(self.tcp_poses) == 0:
            raise ValueError(f"Agent {self.agent_id} has empty trajectory")
        local = t - self.start_step
        idx = int(np.clip(local, 0, len(self.tcp_poses) - 1))
        return self.tcp_poses[idx]

    def qpos_at_global_step(self, t: int) -> np.ndarray:
        """Return joint configuration at global timeline step ``t`` (clamped to endpoints)."""
        if len(self.qpos_seq) == 0:
            raise ValueError(f"Agent {self.agent_id} has empty trajectory")
        local = t - self.start_step
        idx = int(np.clip(local, 0, len(self.qpos_seq) - 1))
        return self.qpos_seq[idx]


@dataclass
class MultiAgentTrajectory:
    """Synchronized / scheduled bundle of per-agent trajectories for a subgoal step."""

    trajectories: Dict[int, AgentTrajectory] = field(default_factory=dict)
    phases: List[List[int]] = field(default_factory=list)  # Ordered execution phases of agent IDs

    @property
    def total_steps(self) -> int:
        if not self.trajectories:
            return 0
        return max(t.end_step for t in self.trajectories.values())

    @property
    def active_agents(self) -> List[int]:
        return sorted([aid for aid, t in self.trajectories.items() if not t.is_idle])


# ---------------------------------------------------------------------------
# Scene Snapshot passed to RoboBrain & RoboChecker
# ---------------------------------------------------------------------------

@dataclass
class ObjectState:
    """Pose, bounding extents, and optional RoboFactory annotation data of a scene object."""

    name: str
    pose: np.ndarray  # [x, y, z, qw, qx, qy, qz]
    half_extents: np.ndarray = field(default_factory=lambda: np.array([0.04, 0.04, 0.04]))
    annotation: Optional[Dict[str, Any]] = None
    is_static: bool = False

    def __post_init__(self) -> None:
        self.pose = np.asarray(self.pose, dtype=np.float64)
        self.half_extents = np.asarray(self.half_extents, dtype=np.float64)


@dataclass
class AgentState:
    """Current kinematic state of a robotic arm agent."""

    agent_id: int
    base_pose: np.ndarray   # [x, y, z, qw, qx, qy, qz]
    qpos: np.ndarray        # (7,) or (9,)
    tcp_pose: np.ndarray    # [x, y, z, qw, qx, qy, qz]
    gripper_open: bool = True

    def __post_init__(self) -> None:
        self.base_pose = np.asarray(self.base_pose, dtype=np.float64)
        self.qpos = np.asarray(self.qpos, dtype=np.float64)
        self.tcp_pose = np.asarray(self.tcp_pose, dtype=np.float64)


@dataclass
class SceneState:
    """Snapshot of the multi-agent environment for planning and validation."""

    task_name: str
    task_instruction: str
    agents: Dict[int, AgentState]
    objects: Dict[str, ObjectState]
    rgb_images: Dict[str, np.ndarray] = field(default_factory=dict)
    depth_images: Dict[str, np.ndarray] = field(default_factory=dict)
    camera_params: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    point_cloud: Optional[np.ndarray] = None  # Optional (N, 3) world-frame scene point cloud
    step_count: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    def summarize_for_prompt(self) -> str:
        """Build a concise structured text summary of agents, objects, and annotated contact points."""
        lines = [f"Task: {self.task_name}", f"Instruction: {self.task_instruction}", ""]
        lines.append(f"Agents ({self.num_agents}):")
        for aid, a in sorted(self.agents.items()):
            bp = np.round(a.base_pose[:3], 3).tolist()
            tp = np.round(a.tcp_pose[:3], 3).tolist()
            g = "OPEN" if a.gripper_open else "CLOSED"
            lines.append(
                f"  - {format_agent_name(aid)} (id={aid}): base={bp}, tcp={tp}, gripper={g}"
            )
        lines.append("")
        lines.append(f"Objects ({len(self.objects)}):")
        for name, obj in sorted(self.objects.items()):
            pos = np.round(obj.pose[:3], 3).tolist()
            ext = np.round(obj.half_extents * 2, 3).tolist()
            desc = f"  - {name}: pos={pos}, size={ext}"
            if obj.annotation:
                cps = obj.annotation.get("contact_points_discription") or obj.annotation.get(
                    "contact_points_description"
                )
                n_cp = len(obj.annotation.get("contact_points_pose", []))
                if cps:
                    cp_str = ", ".join(f"[{i}] {d}" for i, d in enumerate(cps))
                    desc += f", contacts=({cp_str})"
                elif n_cp > 0:
                    desc += f", contacts=({n_cp} annotated poses: ids 0..{n_cp - 1})"
                tps = obj.annotation.get("target_point_discription") or obj.annotation.get(
                    "target_point_description"
                )
                if tps:
                    desc += f", targets={tps}"
            lines.append(desc)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# RoboChecker CheckCode & Validation Feedback (Paper Sec 4.1, 4.2, Fig 6)
# ---------------------------------------------------------------------------

@dataclass
class CheckCall:
    """Single validation call inside a CheckCode program (VI, VD, VSO, VS, VHC)."""

    func: str  # "VI" | "VD" | "VSO" | "VS" | "VHC"
    args: Dict[str, Any]
    source_constraint: str = ""

    def to_checkcode_str(self) -> str:
        """Render in the exact paper Figure 6 CheckCode notation."""
        if self.func == "VI":
            a = format_agent_name(self.args["agent_id"])
            obj = self.args["target_object"]
            cp = self.args.get("contact_point", 0)
            cp_repr = f'"{cp}"' if isinstance(cp, str) else str(cp)
            return f'VI({a}, "{obj}", {cp_repr})'
        if self.func == "VD":
            a = format_agent_name(self.args["agent_id"])
            obj = self.args["target_object"]
            ori = self.args.get("required_orientation", "perpendicular")
            return f'VD({a}, "{obj}", "{ori}")'
        if self.func == "VSO":
            aids = self.args.get("agent_ids")
            if aids is None:
                aids = [self.args["agent_id"]]
            if len(aids) == 1:
                return f"VSO({format_agent_name(aids[0])})"
            formatted = ", ".join(format_agent_name(a) for a in aids)
            return f"VSO([{formatted}])"
        if self.func == "VS":
            aids = self.args["agent_ids"]
            dep = self.args["dependency_type"]
            formatted = ", ".join(format_agent_name(a) for a in aids)
            return f'VS([{formatted}], "{dep}")'
        if self.func == "VHC":
            aids = self.args["agent_ids"]
            formatted = ", ".join(format_agent_name(a) for a in aids)
            return f"VHC([{formatted}])"
        return f"{self.func}({self.args})"


@dataclass
class CheckProgram:
    """Executable CheckCode composed of multiple Constraint Interface calls."""

    calls: List[CheckCall] = field(default_factory=list)
    raw_code: Optional[str] = None

    def render(self) -> str:
        return "\n".join(c.to_checkcode_str() for c in self.calls)


@dataclass
class InterfaceCheckResult:
    """Result from evaluating a single Constraint Interface call."""

    interface: str          # "VI" | "VD" | "VSO" | "VS" | "VHC"
    category: str           # "Logical" | "Spatial" | "Temporal"
    passed: bool
    reason: str
    call_str: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    """Aggregated outcome of RoboChecker evaluating a CheckProgram."""

    passed: bool
    results: List[InterfaceCheckResult] = field(default_factory=list)
    check_program: Optional[CheckProgram] = None

    @property
    def failed_results(self) -> List[InterfaceCheckResult]:
        return [r for r in self.results if not r.passed]

    def to_feedback(self) -> "ConstraintViolationFeedback":
        if self.passed:
            return ConstraintViolationFeedback(
                has_violation=False,
                summary="No Constraint Violation Detected.",
                violations=[],
            )
        violations = [
            f"[{r.category}/{r.interface}] {r.call_str}: {r.reason}"
            for r in self.failed_results
        ]
        summary = (
            f"{len(violations)} constraint violation(s) detected:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )
        return ConstraintViolationFeedback(
            has_violation=True,
            summary=summary,
            violations=violations,
            failed_details=[r.to_dict() for r in self.failed_results],
        )


@dataclass
class ConstraintViolationFeedback:
    """f^pre feedback returned by RoboChecker and fed back into RoboBrain."""

    has_violation: bool = False
    summary: str = "No Constraint Violation Detected."
    violations: List[str] = field(default_factory=list)
    failed_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_prompt_str(self) -> str:
        if not self.has_violation:
            return "No Constraint Violation Detected."
        return self.summary

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
