"""RoboBrain, RoboChecker, and Compositional Constraint Interfaces for RoboFactory.

Public API:
- ``RoboBrain``: Multi-agent subgoal, compositional constraint, and trajectory planner.
- ``RoboChecker`` & ``parse_checkcode``: Constraint compiler, Figure 6 CheckCode DSL, and validator.
- ``RoboFactoryPipeline``: Closed-loop RoboBrain <-> RoboChecker <-> Env orchestrator.
- ``MotionPrimitiveExecutor``: Dry-run motion primitive trajectory generator & executor.
- ``MockRoboFactoryEnv``: Lightweight multi-arm kinematic simulator for offline verification.
- Constraint Interfaces: ``validate_interaction`` (VI), ``validate_direction`` (VD),
  ``validate_height_consistency`` (VHC), ``validate_spatial_occupancy`` (VSO),
  ``validate_scheduling`` (VS), ``VoxelOccupancyGrid``, ``DynamicOccupancyModel``.
"""

from .interfaces import (
    CollisionEvent,
    DynamicOccupancyModel,
    VoxelOccupancyGrid,
    compute_scheduled_phases,
    compute_world_contact_pose,
    compute_world_target_pose,
    panda_forward_kinematics,
    validate_direction,
    validate_height_consistency,
    validate_interaction,
    validate_scheduling,
    validate_spatial_occupancy,
)
from .llm_client import BaseVLMClient, CallableVLMClient, OpenAICompatibleVLMClient
from .mock_env import MockRoboFactoryEnv
from .pipeline import EpisodeReport, RoboFactoryPipeline, StepTrace
from .primitives import MotionPrimitiveExecutor, extract_scene_state_from_env
from .robobrain import RoboBrain
from .robochecker import RoboChecker, parse_checkcode
from .schema import (
    AgentState,
    AgentSubgoal,
    AgentTrajectory,
    CheckCall,
    CheckProgram,
    CompositionalConstraints,
    ConstraintConfig,
    ConstraintViolationFeedback,
    InterfaceCheckResult,
    LogicalConstraint,
    MultiAgentTrajectory,
    ObjectState,
    PrimitiveAction,
    SceneState,
    SpatialConstraint,
    SubgoalPlan,
    TemporalConstraint,
    ValidationResult,
    format_agent_name,
    normalize_agent_id,
)

__all__ = [
    "AgentState",
    "AgentSubgoal",
    "AgentTrajectory",
    "BaseVLMClient",
    "CallableVLMClient",
    "CheckCall",
    "CheckProgram",
    "CollisionEvent",
    "CompositionalConstraints",
    "ConstraintConfig",
    "ConstraintViolationFeedback",
    "DynamicOccupancyModel",
    "EpisodeReport",
    "InterfaceCheckResult",
    "LogicalConstraint",
    "MockRoboFactoryEnv",
    "MotionPrimitiveExecutor",
    "MultiAgentTrajectory",
    "ObjectState",
    "OpenAICompatibleVLMClient",
    "PrimitiveAction",
    "RoboBrain",
    "RoboChecker",
    "RoboFactoryPipeline",
    "SceneState",
    "SpatialConstraint",
    "StepTrace",
    "SubgoalPlan",
    "TemporalConstraint",
    "ValidationResult",
    "VoxelOccupancyGrid",
    "compute_scheduled_phases",
    "compute_world_contact_pose",
    "compute_world_target_pose",
    "extract_scene_state_from_env",
    "format_agent_name",
    "normalize_agent_id",
    "panda_forward_kinematics",
    "parse_checkcode",
    "validate_direction",
    "validate_height_consistency",
    "validate_interaction",
    "validate_scheduling",
    "validate_spatial_occupancy",
]
