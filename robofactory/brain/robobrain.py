"""RoboBrain: Multi-Agent Subgoal, Compositional Constraint, and Trajectory Planner.

Implements Equation (1) and Section 4.1 / Appendix A of the RoboFactory paper:
    G^next, C = F_VLM(O, G_global, G^pre, f^pre)

Supports two interchangeable planning backends:
1. **VLM/LLM Backend** (``vlm_client`` provided): queries GPT-4o / Qwen-VL /
   DeepSeek / any OpenAI-compatible VLM with global + ego RGB views, current
   state, previous subgoals, and RoboChecker violation feedback ``f^pre``.
2. **Heuristic Multi-Agent Backend** (``vlm_client=None``): deterministic,
   zero-cost task planners covering RoboFactory benchmark tasks with genuine
   feedback-driven constraint repair when RoboChecker reports violations.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .interfaces.temporal import compute_scheduled_phases
from .llm_client import BaseVLMClient
from .prompts import ROBOBRAIN_SYSTEM_PROMPT, build_robobrain_user_prompt
from .schema import (
    AgentSubgoal,
    CompositionalConstraints,
    ConstraintConfig,
    ConstraintViolationFeedback,
    LogicalConstraint,
    PrimitiveAction,
    SceneState,
    SpatialConstraint,
    SubgoalPlan,
    TemporalConstraint,
    normalize_agent_id,
)


def _parse_vlm_subgoal_plan(
    data: Dict[str, Any],
    step_index: int,
    num_agents: int,
    raw_text: Optional[str] = None,
) -> SubgoalPlan:
    """Convert raw VLM JSON output into a typed ``SubgoalPlan``."""
    done = bool(data.get("done", False))
    reasoning = str(data.get("reasoning", ""))

    raw_subgoals = data.get("Subgoals", data.get("subgoals", {})) or {}
    subgoals: Dict[int, AgentSubgoal] = {}
    for k, v in raw_subgoals.items():
        aid = normalize_agent_id(k)
        if isinstance(v, str):
            subgoals[aid] = AgentSubgoal(agent_id=aid, description=v, actions=[], phase=0)
        elif isinstance(v, dict):
            desc = str(v.get("description", v.get("subgoal", "")))
            phase = int(v.get("phase", 0))
            actions: List[PrimitiveAction] = []
            for a_item in v.get("actions", []) or []:
                if isinstance(a_item, dict) and "primitive" in a_item:
                    actions.append(
                        PrimitiveAction(
                            primitive=str(a_item["primitive"]),
                            agent_id=aid,
                            params=dict(a_item.get("params", {}) or {}),
                        )
                    )
            subgoals[aid] = AgentSubgoal(agent_id=aid, description=desc, actions=actions, phase=phase)

    # Ensure every agent has an entry (default to idle wait)
    for aid in range(num_agents):
        if aid not in subgoals:
            subgoals[aid] = AgentSubgoal(
                agent_id=aid,
                description="Stay still.",
                actions=[PrimitiveAction("wait", aid, {"steps": 1})],
                phase=0,
            )

    raw_constraints = data.get("Constraints", data.get("constraints", {})) or {}
    constraints = CompositionalConstraints.from_paper_json(raw_constraints)

    return SubgoalPlan(
        step_index=step_index,
        subgoals=subgoals,
        constraints=constraints,
        done=done,
        reasoning=reasoning,
        raw_response=raw_text,
    )


# ---------------------------------------------------------------------------
# Built-in Heuristic Multi-Agent Task Plans (for offline testing & ablations)
# ---------------------------------------------------------------------------

def _wait(aid: int, desc: str = "Stay still.", phase: int = 0) -> AgentSubgoal:
    return AgentSubgoal(
        agent_id=aid,
        description=desc,
        actions=[PrimitiveAction("wait", aid, {"steps": 1})],
        phase=phase,
    )


def _plan_lift_barrier(step_idx: int, scene: SceneState, cfg: ConstraintConfig) -> SubgoalPlan:
    """2-Agent LiftBarrier task (Table 6 & Figure 7)."""
    if step_idx == 0:
        # Both arms move to opposite ends of the barrier simultaneously & grasp
        p1 = 0
        p2 = 0 if cfg.enable_temporal else 1  # Without temporal sync, naive sequential planning
        subgoals = {
            0: AgentSubgoal(
                0,
                "Move to barrier end 1 and grasp it.",
                [
                    PrimitiveAction("move_to_contact", 0, {"object": "barrier", "contact_id": 1, "offset": [0, 0, 0.08]}),
                    PrimitiveAction("move_to_contact", 0, {"object": "barrier", "contact_id": 1}),
                    PrimitiveAction("close_gripper", 0),
                ],
                phase=p1,
            ),
            1: AgentSubgoal(
                1,
                "Move to barrier end 2 and grasp it.",
                [
                    PrimitiveAction("move_to_contact", 1, {"object": "barrier", "contact_id": 2, "offset": [0, 0, 0.08]}),
                    PrimitiveAction("move_to_contact", 1, {"object": "barrier", "contact_id": 2}),
                    PrimitiveAction("close_gripper", 1),
                ],
                phase=p2,
            ),
        }
        constraints = CompositionalConstraints(
            logical=[
                LogicalConstraint([0], "Agent_1 grasps barrier at contact point 1.", "barrier", 1, "perpendicular", "interaction"),
                LogicalConstraint([1], "Agent_2 grasps barrier at contact point 2.", "barrier", 2, "perpendicular", "interaction"),
                LogicalConstraint([0], "Agent_1 gripper perpendicular to barrier.", "barrier", 1, "perpendicular", "direction"),
                LogicalConstraint([1], "Agent_2 gripper perpendicular to barrier.", "barrier", 2, "perpendicular", "direction"),
            ],
            spatial=[
                SpatialConstraint([0, 1], "Avoid collision between Agent_1 and Agent_2."),
            ],
            temporal=[
                TemporalConstraint([0, 1], "Simultaneous", "Agent_1 and Agent_2 grasp both barrier ends simultaneously."),
            ],
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 0: Dual-arm grasp of barrier ends.")

    if step_idx == 1:
        subgoals = {
            0: AgentSubgoal(
                0,
                "Lift barrier end 1 vertically by 0.2m.",
                [PrimitiveAction("move_relative", 0, {"delta": [0.0, 0.0, 0.2], "object": "barrier"})],
                phase=0,
            ),
            1: AgentSubgoal(
                1,
                "Lift barrier end 2 vertically by 0.2m in sync with Agent_1.",
                [PrimitiveAction("move_relative", 1, {"delta": [0.0, 0.0, 0.2], "object": "barrier"})],
                phase=0,
            ),
        }
        constraints = CompositionalConstraints(
            logical=[
                LogicalConstraint([0, 1], "Keep the gripper height consistent between Agent_1 and Agent_2.", "barrier", constraint_subtype="height_consistency"),
            ],
            spatial=[SpatialConstraint([0, 1], "Avoid collision between Agent_1 and Agent_2.")],
            temporal=[
                TemporalConstraint([0, 1], "Simultaneous", "Agent_1 and Agent_2 lift the barrier simultaneously.", sync_height=True),
            ],
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 1: Synchronized dual-arm lift.")

    return SubgoalPlan(step_idx, {0: _wait(0), 1: _wait(1)}, CompositionalConstraints(), done=True, reasoning="Barrier lifted.")


def _plan_place_food(step_idx: int, scene: SceneState, cfg: ConstraintConfig) -> SubgoalPlan:
    """2-Agent PlaceFood task: Agent_2 (id=1) lifts pot lid, Agent_1 (id=0) places meat inside."""
    if step_idx == 0:
        subgoals = {
            0: AgentSubgoal(
                0,
                "Approach and grasp the meat.",
                [
                    PrimitiveAction("move_to_contact", 0, {"object": "meat", "contact_id": 0, "offset": [0, 0, 0.15]}),
                    PrimitiveAction("move_to_contact", 0, {"object": "meat", "contact_id": 0}),
                    PrimitiveAction("close_gripper", 0),
                    PrimitiveAction("move_relative", 0, {"delta": [0, 0, 0.15], "object": "meat"}),
                ],
                phase=0,
            ),
            1: AgentSubgoal(
                1,
                "Approach pot lid handle, grasp, and lift lid.",
                [
                    PrimitiveAction("move_to_contact", 1, {"object": "pot", "contact_id": 3, "offset": [0, 0, 0.20]}),
                    PrimitiveAction("move_to_contact", 1, {"object": "pot", "contact_id": 3}),
                    PrimitiveAction("close_gripper", 1),
                    PrimitiveAction("move_relative", 1, {"delta": [0, 0, 0.30], "object": "pot"}),
                ],
                phase=0 if cfg.enable_temporal else 1,
            ),
        }
        constraints = CompositionalConstraints(
            logical=[
                LogicalConstraint([0], "Agent_1 grasps meat at contact 0.", "meat", 0, "perpendicular", "interaction"),
                LogicalConstraint([1], "Agent_2 grasps pot lid at contact 3.", "pot", 3, "perpendicular", "interaction"),
            ],
            spatial=[SpatialConstraint([0, 1], "Avoid collision between Agent_1 and Agent_2.")],
            temporal=[
                TemporalConstraint([0, 1], "Simultaneous", "Agent_1 picks meat while Agent_2 opens pot lid simultaneously."),
            ],
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 0: Pick meat & lift pot lid.")

    if step_idx == 1:
        subgoals = {
            0: AgentSubgoal(
                0,
                "Move meat over open pot and release it inside.",
                [
                    PrimitiveAction("move_to_target", 0, {"object": "pot", "target_id": 0}),
                    PrimitiveAction("open_gripper", 0),
                ],
                phase=0,
            ),
            1: _wait(1, "Hold pot lid elevated.", phase=0),
        }
        constraints = CompositionalConstraints(
            logical=[
                LogicalConstraint([0], "Agent_1 places meat at pot target center.", "pot", "target", constraint_subtype="interaction"),
            ],
            spatial=[SpatialConstraint([0], "Avoid collision between Agent_1 and Agent_2.")],
            temporal=[
                TemporalConstraint([1, 0], "Sequential", "Agent_2 opens lid before Agent_1 places meat inside."),
            ],
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 1: Place meat in pot.")

    return SubgoalPlan(step_idx, {0: _wait(0), 1: _wait(1)}, CompositionalConstraints(), done=True, reasoning="Food placed.")


def _plan_take_photo(step_idx: int, scene: SceneState, cfg: ConstraintConfig) -> SubgoalPlan:
    """4-Agent TakePhoto task (Figure 1, Figure 2, Figure 6 of the paper).

    Note indexing from robofactory/planner/solutions/take_photo.py:
      - id 0 (Agent_1): camera handle1 (contact_id=1)
      - id 1 (Agent_2): camera handle2 (contact_id=0)
      - id 2 (Agent_3): meat / steak   (contact_id=0)
      - id 3 (Agent_4): press shutter  (contact_id=2)
    """
    if step_idx == 0:
        subgoals = {
            0: AgentSubgoal(
                0,
                "Grasp the camera handle1.",
                [PrimitiveAction("move_to_contact", 0, {"object": "camera", "contact_id": 1})],
                phase=0,
            ),
            1: AgentSubgoal(
                1,
                "Grasp the camera handle2.",
                [PrimitiveAction("move_to_contact", 1, {"object": "camera", "contact_id": 0})],
                phase=0,
            ),
            2: AgentSubgoal(
                2,
                "Grasp the meat.",
                [
                    PrimitiveAction("move_to_contact", 2, {"object": "meat", "contact_id": 0, "offset": [0, 0, 0.10]}),
                    PrimitiveAction("move_to_contact", 2, {"object": "meat", "contact_id": 0}),
                    PrimitiveAction("close_gripper", 2),
                ],
                phase=0 if cfg.enable_temporal else 1,
            ),
            3: _wait(3, "Wait before pressing camera shutter.", phase=1),
        }
        constraints = CompositionalConstraints(
            logical=[
                LogicalConstraint([0], "Agent_1 interacts with camera handle1.", "camera", "handle1", constraint_subtype="interaction"),
                LogicalConstraint([1], "Agent_2 interacts with camera handle2.", "camera", "handle2", constraint_subtype="interaction"),
                LogicalConstraint([2], "Agent_3 gripper is perpendicular to meat.", "meat", 0, "perpendicular", "direction"),
            ],
            spatial=[
                SpatialConstraint([0], "Avoid collision between Agent_1 and other Agents."),
                SpatialConstraint([1], "Avoid collision between Agent_2 and other Agents."),
                SpatialConstraint([2], "Avoid collision between Agent_3 and other Agents."),
            ],
            temporal=[
                TemporalConstraint([0, 1, 2], "Simultaneous", "Agent_1, Agent_2 and Agent_3 move at the same time."),
                TemporalConstraint([0, 3], "Sequential", "Agent_4 moves after Agent_1."),
                TemporalConstraint([1, 3], "Sequential", "Agent_4 moves after Agent_2."),
                TemporalConstraint([2, 3], "Sequential", "Agent_4 moves after Agent_3."),
            ],
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 0: Grasp camera handles and steak.")

    if step_idx == 1:
        a2_base = scene.agents[2].base_pose[:3]
        meat_target_x = float(a2_base[0]) - 0.7
        meat_target_y = float(a2_base[1])
        meat_cur = scene.agents[2].tcp_pose
        meat_align_pose = meat_cur.copy()
        meat_align_pose[0] = meat_target_x
        meat_align_pose[1] = meat_target_y
        meat_align_pose[2] += 0.25

        subgoals = {
            0: AgentSubgoal(
                0,
                "Lift camera handle1 by 0.15m.",
                [PrimitiveAction("move_relative", 0, {"delta": [0.0, 0.0, 0.15], "object": "camera"})],
                phase=0,
            ),
            1: AgentSubgoal(
                1,
                "Lift camera handle2 by 0.15m.",
                [PrimitiveAction("move_relative", 1, {"delta": [0.0, 0.0, 0.15], "object": "camera"})],
                phase=0,
            ),
            2: AgentSubgoal(
                2,
                "Lift meat to align with camera.",
                [PrimitiveAction("move_to_pose", 2, {"pose": meat_align_pose.tolist(), "object": "meat"})],
                phase=0,
            ),
            3: _wait(3, "Wait for camera & meat alignment before pressing shutter.", phase=1),
        }
        constraints = CompositionalConstraints(
            logical=[
                LogicalConstraint([0, 1], "Keep the gripper height consistent between Agent_1 and Agent_2.", "camera", constraint_subtype="height_consistency"),
            ],
            spatial=[
                SpatialConstraint([0, 1, 2], "Avoid collision among Agent_1, Agent_2, Agent_3 and Agent_4."),
            ],
            temporal=[
                TemporalConstraint([0, 1, 2], "Simultaneous", "Agent_1, Agent_2 and Agent_3 lift simultaneously.", sync_height=False),
                TemporalConstraint([0, 1], "Simultaneous", "Agent_1 and Agent_2 lift camera horizontally.", sync_height=True),
                TemporalConstraint([0, 3], "Sequential", "Agent_4 moves after Agent_1."),
            ],
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 1: Lift camera & align meat.")

    if step_idx == 2:
        subgoals = {
            0: _wait(0, "Hold camera steady.", phase=0),
            1: _wait(1, "Hold camera steady.", phase=0),
            2: _wait(2, "Hold meat aligned with camera.", phase=0),
            3: AgentSubgoal(
                3,
                "Close gripper and press the camera shutter.",
                [
                    PrimitiveAction("close_gripper", 3),
                    PrimitiveAction("move_to_contact", 3, {"object": "camera", "contact_id": 2}),
                    PrimitiveAction("move_relative", 3, {"delta": [0.0, 0.0, -0.03], "object": "camera"}),
                ],
                phase=0,
            ),
        }
        constraints = CompositionalConstraints(
            logical=[
                LogicalConstraint([3], "Agent_4 interacts with camera shutter contact point.", "camera", "shutter", constraint_subtype="interaction"),
                LogicalConstraint([3], "Agent_4 gripper is perpendicular to camera.", "camera", "shutter", "perpendicular", "direction"),
            ],
            spatial=[
                SpatialConstraint([3], "Avoid collision between Agent_4 and other Agents."),
            ],
            temporal=[],
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 2: Press camera shutter.")

    return SubgoalPlan(
        step_idx,
        {i: _wait(i) for i in range(scene.num_agents)},
        CompositionalConstraints(),
        done=True,
        reasoning="Photo captured.",
    )


def _plan_multi_stack_cube(step_idx: int, scene: SceneState, cfg: ConstraintConfig) -> SubgoalPlan:
    """2-Agent or 3-Agent StackCube task (TwoRobotsStackCube / ThreeRobotsStackCube)."""
    n = scene.num_agents
    cubes = [c for c in ("cubeA", "cubeB", "cubeC") if c in scene.objects][:n]
    goal_name = "goal_region" if "goal_region" in scene.objects else cubes[0]

    if step_idx == 0:
        # All robots pick up their respective cubes simultaneously
        subgoals: Dict[int, AgentSubgoal] = {}
        logical: List[LogicalConstraint] = []
        for i, cname in enumerate(cubes):
            subgoals[i] = AgentSubgoal(
                i,
                f"Pick up {cname} and lift it clear of the table.",
                [
                    PrimitiveAction("move_to_grasp_obb", i, {"object": cname, "offset": [0, 0, 0.08]}),
                    PrimitiveAction("move_to_grasp_obb", i, {"object": cname}),
                    PrimitiveAction("close_gripper", i),
                    PrimitiveAction("move_relative", i, {"delta": [0, 0, 0.25], "object": cname}),
                ],
                phase=0 if cfg.enable_temporal else i,
            )
            logical.append(
                LogicalConstraint([i], f"Agent_{i + 1} grasps {cname} top-down.", cname, "obb_center", "top_down", "direction")
            )
        constraints = CompositionalConstraints(
            logical=logical,
            spatial=[SpatialConstraint(list(range(n)), "Avoid collision among all cube-picking agents.")],
            temporal=(
                [TemporalConstraint(list(range(n)), "Simultaneous", "All agents pick their cubes simultaneously.")]
                if n >= 2
                else []
            ),
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 0: Pick up cubes.")

    if step_idx == 1:
        # Sequential placement into shared goal stack zone (chronological workspace sharing!)
        subgoals = {}
        temporal: List[TemporalConstraint] = []
        for i, cname in enumerate(cubes):
            target = goal_name if i == 0 else cubes[i - 1]
            # Place then retreat back upward so the next robot can enter the shared goal region cleanly
            retreat_dir = scene.agents[i].base_pose[:3] - scene.objects[goal_name].pose[:3]
            retreat_xy = retreat_dir[:2] / max(1e-6, float(np.linalg.norm(retreat_dir[:2]))) * 0.25
            subgoals[i] = AgentSubgoal(
                i,
                f"Place {cname} onto {target} at goal region and retreat from shared stack zone.",
                [
                    PrimitiveAction("move_for_stack", i, {"target_object": goal_name, "height_offset": 0.02 + 0.04 * i}),
                    PrimitiveAction("open_gripper", i),
                    PrimitiveAction("move_relative", i, {"delta": [float(retreat_xy[0]), float(retreat_xy[1]), 0.22]}),
                ],
                phase=i,  # Strict sequential phases for stacking order + chronological space sharing
            )
            if i > 0:
                temporal.append(
                    TemporalConstraint(
                        [i - 1, i],
                        "Sequential",
                        f"Agent_{i} must place {cubes[i - 1]} before Agent_{i + 1} places {cname}.",
                    )
                )
                temporal.append(
                    TemporalConstraint(
                        [i - 1, i],
                        "ChronologicalSharing",
                        f"Agent_{i} and Agent_{i + 1} share the goal stacking zone chronologically.",
                    )
                )
        constraints = CompositionalConstraints(
            logical=[],
            spatial=[SpatialConstraint(list(range(n)), "Avoid collision in the shared stacking region.")],
            temporal=temporal,
        )
        return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Step 1: Sequential cube stacking.")

    return SubgoalPlan(
        step_idx,
        {i: _wait(i) for i in range(n)},
        CompositionalConstraints(),
        done=True,
        reasoning="Cubes stacked.",
    )


def _plan_generic(step_idx: int, scene: SceneState, cfg: ConstraintConfig) -> SubgoalPlan:
    """Generic multi-agent fallback planner for any other RoboFactory task."""
    if step_idx >= 1:
        return SubgoalPlan(
            step_idx,
            {i: _wait(i) for i in range(scene.num_agents)},
            CompositionalConstraints(),
            done=True,
            reasoning="Generic plan finished.",
        )

    obj_names = [k for k, v in scene.objects.items() if not v.is_static] or list(scene.objects.keys())
    subgoals: Dict[int, AgentSubgoal] = {}
    logical: List[LogicalConstraint] = []
    for aid in range(scene.num_agents):
        if obj_names:
            obj = obj_names[aid % len(obj_names)]
            subgoals[aid] = AgentSubgoal(
                aid,
                f"Approach and grasp {obj}.",
                [
                    PrimitiveAction("move_to_contact", aid, {"object": obj, "contact_id": 0}),
                    PrimitiveAction("close_gripper", aid),
                    PrimitiveAction("move_relative", aid, {"delta": [0.0, 0.0, 0.15]}),
                ],
                phase=aid if not cfg.enable_temporal else 0,
            )
            logical.append(LogicalConstraint([aid], f"Agent_{aid + 1} interacts with {obj}.", obj, 0, constraint_subtype="interaction"))
        else:
            subgoals[aid] = _wait(aid)

    constraints = CompositionalConstraints(
        logical=logical,
        spatial=[SpatialConstraint(list(range(scene.num_agents)), "Avoid collisions between agents.")],
        temporal=[],
    )
    return SubgoalPlan(step_idx, subgoals, constraints, done=False, reasoning="Generic single-step grasp-lift plan.")


_TASK_PLANNERS: Dict[str, Callable[[int, SceneState, ConstraintConfig], SubgoalPlan]] = {
    "liftbarrier": _plan_lift_barrier,
    "placefood": _plan_place_food,
    "takephoto": _plan_take_photo,
    "tworobotsstackcube": _plan_multi_stack_cube,
    "threerobotsstackcube": _plan_multi_stack_cube,
    "stackcube": _plan_multi_stack_cube,
}


# ---------------------------------------------------------------------------
# RoboBrain Class
# ---------------------------------------------------------------------------

class RoboBrain:
    """High-level multi-agent planner + compositional constraint generator + feedback replanner."""

    def __init__(
        self,
        vlm_client: Optional[BaseVLMClient] = None,
        config: Optional[ConstraintConfig] = None,
    ):
        self.vlm_client = vlm_client
        self.config = config or ConstraintConfig()

    def plan_next(
        self,
        scene_state: SceneState,
        step_index: int,
        previous_subgoals: Optional[List[SubgoalPlan]] = None,
        feedback: Optional[ConstraintViolationFeedback] = None,
        last_failed_plan: Optional[SubgoalPlan] = None,
    ) -> SubgoalPlan:
        """Generate ``(G^next, C)`` given current observations, history, and feedback ``f^pre``."""
        prev = previous_subgoals or []

        # 1. VLM/LLM Backend (Paper Eq. 1)
        if self.vlm_client is not None:
            user_prompt = build_robobrain_user_prompt(scene_state, prev, feedback)
            raw = self.vlm_client.generate(
                system_prompt=ROBOBRAIN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                images=scene_state.rgb_images or None,
            )
            from .llm_client import extract_json_object

            parsed = extract_json_object(raw)
            return _parse_vlm_subgoal_plan(parsed, step_index, scene_state.num_agents, raw_text=raw)

        # 2. Heuristic / Deterministic Backend with Feedback-Driven Repair
        if feedback is not None and feedback.has_violation and last_failed_plan is not None:
            return self.repair_plan_from_feedback(last_failed_plan, feedback, scene_state)

        task_key = scene_state.task_name.replace("-rf", "").replace("_", "").replace(" ", "").lower()
        planner_fn = _TASK_PLANNERS.get(task_key, _plan_generic)
        return planner_fn(step_index, scene_state, self.config)

    def repair_plan_from_feedback(
        self,
        failed_plan: SubgoalPlan,
        feedback: ConstraintViolationFeedback,
        scene_state: SceneState,
    ) -> SubgoalPlan:
        """Analyze RoboChecker's ``ConstraintViolationFeedback`` and repair the failed plan.

        Handles all 4 Constraint Interface failure modes:
        - ``VI`` (wrong contact point): updates ``move_to_contact`` to the expected contact ID & removes bad offsets.
        - ``VD`` (wrong gripper direction): switches ``move_to_pose``/misoriented action to ``move_to_contact`` or fixes orientation.
        - ``VSO`` (spatial collision): separates colliding agents into sequential phases and appends a retreat clearance motion.
        - ``VS`` (temporal scheduling violation): fixes Sequential ordering (phase ordering), Simultaneous alignment (shared phase), or ChronologicalSharing separation.
        - ``VHC`` (height inconsistency): aligns synchronized lift agents into the same phase and equalizes Z delta.
        """
        repaired = deepcopy(failed_plan)
        notes: List[str] = []

        for detail in feedback.failed_details:
            iface = detail.get("interface", "")
            info = detail.get("details", {}) or {}

            # --- Repair VI: Contact Point Mismatch ---
            if iface == "VI":
                aid = info.get("agent_id")
                obj = info.get("object")
                cid = info.get("contact_id")
                if aid is not None and aid in repaired.subgoals and obj is not None:
                    sg = repaired.subgoals[aid]
                    fixed_any = False
                    for act in sg.actions:
                        if act.primitive in ("move_to_contact", "move_to_pose", "move_to_grasp_obb"):
                            act.primitive = "move_to_contact"
                            act.params = {"object": obj, "contact_id": cid if cid is not None else 0, "pre_dis": 0.0}
                            fixed_any = True
                            break
                    if not fixed_any:
                        sg.actions.insert(
                            0,
                            PrimitiveAction("move_to_contact", aid, {"object": obj, "contact_id": cid or 0}),
                        )
                    notes.append(f"VI repair: snapped Agent_{aid + 1} to '{obj}' contact_id={cid}.")

            # --- Repair VD: Orientation Mismatch ---
            elif iface == "VD":
                # Find agent referenced in call_str or constraints
                for lc in repaired.constraints.logical:
                    if lc.constraint_subtype == "direction" or lc.required_orientation:
                        for aid in lc.agents:
                            if aid in repaired.subgoals and lc.target_object:
                                sg = repaired.subgoals[aid]
                                for act in sg.actions:
                                    if act.primitive in ("move_to_pose", "move_relative"):
                                        act.primitive = "move_to_contact"
                                        act.params = {
                                            "object": lc.target_object,
                                            "contact_id": lc.contact_point if lc.contact_point is not None else 0,
                                        }
                                        notes.append(
                                            f"VD repair: replaced misaligned move of Agent_{aid + 1} with annotated contact pose."
                                        )

            # --- Repair VSO: Spatial Collision ---
            elif iface == "VSO":
                for ev in info.get("events", []):
                    if ev.get("type") == "agent_collision":
                        a, b = ev["agents"]
                        if a in repaired.subgoals and b in repaired.subgoals:
                            # Put agent b in a later phase and ensure agent a retreats clear afterward
                            if repaired.subgoals[b].phase <= repaired.subgoals[a].phase:
                                repaired.subgoals[b].phase = repaired.subgoals[a].phase + 1
                            # Add upward & base-ward retreat for agent a if it doesn't already retreat
                            a_base = scene_state.agents[a].base_pose[:3]
                            col_pt = np.asarray(ev.get("world_pos", [0, 0, 0]), dtype=np.float64)
                            retreat_vec = a_base - col_pt
                            retreat_vec[2] = 0.0
                            norm = float(np.linalg.norm(retreat_vec))
                            retreat_xy = (retreat_vec[:2] / norm * 0.25) if norm > 1e-4 else np.array([0.0, 0.0])
                            repaired.subgoals[a].actions.append(
                                PrimitiveAction(
                                    "move_relative",
                                    a,
                                    {"delta": [float(retreat_xy[0]), float(retreat_xy[1]), 0.22]},
                                )
                            )
                            notes.append(
                                f"VSO repair: staggered Agent_{b + 1} to phase {repaired.subgoals[b].phase} "
                                f"and added clearance retreat for Agent_{a + 1}."
                            )
                    elif ev.get("type") == "restricted_zone":
                        aid = ev.get("agent")
                        if aid is not None and aid in repaired.subgoals:
                            for act in repaired.subgoals[aid].actions:
                                if act.primitive == "move_to_pose" and "pose" in act.params:
                                    act.params["pose"] = list(act.params["pose"])
                                    act.params["pose"][2] += 0.25
                            notes.append(f"VSO repair: lifted Agent_{aid + 1} trajectory above restricted zone.")

            # --- Repair VS: Temporal Scheduling Violation ---
            elif iface == "VS":
                dep = str(info.get("dependency", "")).lower()
                if dep == "sequential" or "prev_agent" in info:
                    a_prev = info.get("prev_agent")
                    a_next = info.get("next_agent")
                    if a_prev is not None and a_next is not None:
                        repaired.subgoals[a_next].phase = max(
                            repaired.subgoals[a_next].phase,
                            repaired.subgoals[a_prev].phase + 1,
                        )
                        notes.append(
                            f"VS repair: moved Agent_{a_next + 1} to phase {repaired.subgoals[a_next].phase} "
                            f"after Agent_{a_prev + 1}."
                        )
                elif dep == "simultaneous" or "start_spread" in info or "missing_or_idle" in info:
                    # Group simultaneous agents into the minimum common phase
                    for tc in repaired.constraints.temporal:
                        if tc.dependency_type.lower() == "simultaneous":
                            min_p = min(repaired.subgoals[a].phase for a in tc.agents if a in repaired.subgoals)
                            for a in tc.agents:
                                if a in repaired.subgoals:
                                    repaired.subgoals[a].phase = min_p
                            notes.append(
                                f"VS repair: aligned simultaneous agents {[a + 1 for a in tc.agents]} to phase {min_p}."
                            )
                elif "shared_voxel_count" in info and "agents" in info:
                    a, b = info["agents"]
                    repaired.subgoals[b].phase = max(
                        repaired.subgoals[b].phase,
                        repaired.subgoals[a].phase + 1,
                    )
                    notes.append(
                        f"VS repair: separated chronologically-sharing Agent_{b + 1} to phase {repaired.subgoals[b].phase}."
                    )

            # --- Repair VHC: Height Consistency ---
            elif iface == "VHC":
                for lc in repaired.constraints.logical:
                    if lc.constraint_subtype == "height_consistency" and len(lc.agents) >= 2:
                        min_p = min(repaired.subgoals[a].phase for a in lc.agents if a in repaired.subgoals)
                        # Compute target max Z delta across participating agents and equalize
                        deltas = []
                        for a in lc.agents:
                            for act in repaired.subgoals[a].actions:
                                if act.primitive == "move_relative":
                                    deltas.append(float(act.params.get("delta", [0, 0, 0])[2]))
                        target_dz = float(np.mean(deltas)) if deltas else 0.2
                        for a in lc.agents:
                            repaired.subgoals[a].phase = min_p
                            for act in repaired.subgoals[a].actions:
                                if act.primitive == "move_relative":
                                    d = list(act.params.get("delta", [0.0, 0.0, 0.0]))
                                    d[2] = target_dz
                                    act.params["delta"] = d
                        notes.append(
                            f"VHC repair: synchronized phases & equalized lift delta_z={target_dz:.3f}m."
                        )

        # If no specific rule matched, fall back to recomputing DAG phases from temporal constraints
        if not notes and repaired.constraints.temporal:
            phases = compute_scheduled_phases(
                list(repaired.subgoals.keys()), repaired.constraints.temporal
            )
            for p_idx, group in enumerate(phases):
                for aid in group:
                    repaired.subgoals[aid].phase = p_idx
            notes.append(f"Recomputed phase schedule from temporal constraints: {phases}")

        repaired.reasoning = f"Replanned after violation: {' '.join(notes) or feedback.summary}"
        return repaired
