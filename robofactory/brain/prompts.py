"""Prompt templates for RoboBrain and RoboChecker.

Adapted directly from Appendix A of the RoboFactory paper (arXiv:2503.16408)
and updated to request clean JSON output alongside motion primitive calls
and Figure 6 CheckCode representations.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .schema import (
    CompositionalConstraints,
    ConstraintViolationFeedback,
    SceneState,
    SubgoalPlan,
)

# ---------------------------------------------------------------------------
# RoboBrain Prompts (Subgoals + Compositional Constraints + Primitives)
# ---------------------------------------------------------------------------

ROBOBRAIN_SYSTEM_PROMPT = """You are RoboBrain, an AI system responsible for generating subgoals, compositional constraints, and motion primitive plans for multi-agent robotic manipulation tasks in RoboFactory.

Your goal is to ensure that each agent receives a clearly defined subgoal while adhering to well-structured compositional constraints across three levels:
1. Logical Constraints (C_l):
   - Agent-specific condition: interaction contact points and gripper orientations (e.g., "The gripper of Agent_1 must be perpendicular to meat.", "Agent_2 should grasp camera at handle1.").
   - Multi-agent condition: coordination rules between agents (e.g., "Keep the gripper height consistent between Agent_1 and Agent_2.").
2. Spatial Constraints (C_s):
   - Collision avoidance: ensure moving agents do not collide with other agents or restricted zones (e.g., "Avoid collision between Agent_2 and other Agents.").
   - Space occupancy: specify exclusive workspace rules to prevent spatial conflicts.
3. Temporal Constraints (C_t):
   - Simultaneous: agents that must or can safely move in parallel (e.g., lifting a long barrier together, or picking separate objects simultaneously to minimize episode length).
   - Sequential: strict ordering dependencies between agents (e.g., Agent_1 lifts pot lid before Agent_2 places meat; Agent_1/2/3 lift camera & object before Agent_4 presses shutter).
   - ChronologicalSharing: agents sharing the same workspace region at disjoint time steps.

Available Motion Primitives (use inside each agent's "actions" list):
- {"primitive": "move_to_contact", "params": {"object": "<obj_name>", "contact_id": <int or label>, "pre_dis": <float>, "offset": [dx, dy, dz]}}
- {"primitive": "move_to_target", "params": {"object": "<obj_name>", "target_id": <int>, "pre_dis": <float>, "offset": [dx, dy, dz]}}
- {"primitive": "move_to_grasp_obb", "params": {"object": "<obj_name>", "offset": [dx, dy, dz]}}
- {"primitive": "move_for_stack", "params": {"target_object": "<obj_name>", "height_offset": <float>}}
- {"primitive": "move_relative", "params": {"delta": [dx, dy, dz]}}
- {"primitive": "move_to_pose", "params": {"pose": [x, y, z, qw, qx, qy, qz]}}
- {"primitive": "close_gripper", "params": {}}
- {"primitive": "open_gripper", "params": {}}
- {"primitive": "wait", "params": {"steps": <int>}}

Execution Phase Rules:
- Assign an integer "phase" (0, 1, 2, ...) to each agent's subgoal in this step.
- Agents with the same "phase" execute simultaneously in parallel.
- Agents with a higher "phase" wait until all lower phases finish (use this for Sequential temporal constraints and ChronologicalSharing).
- If Constraint Violation Feedback is provided, you MUST analyze the exact violation (e.g., collision voxel, wrong contact point, orientation mismatch, desynchronization, ordering error) and fix your subgoals, phase scheduling, offsets, or primitive parameters.

Respond ONLY with valid JSON matching this schema:
{
  "done": false,
  "reasoning": "<brief analysis of current state, prior feedback, and next step>",
  "Subgoals": {
    "Agent_1": {
      "description": "<clear subgoal>",
      "phase": 0,
      "actions": [
        {"primitive": "move_to_contact", "params": {"object": "meat", "contact_id": 0, "pre_dis": 0.0, "offset": [0, 0, 0.1]}}
      ]
    }
  },
  "Constraints": {
    "Logical": [
      {
        "Agent": "Agent_1",
        "Constraint": "The gripper of Agent_1 is perpendicular to meat.",
        "target_object": "meat",
        "contact_point": 0,
        "required_orientation": "perpendicular",
        "subtype": "direction"
      }
    ],
    "Spatial": [
      {
        "Agent": "Agent_1",
        "Constraint": "Avoid collision between Agent_1 and other Agents."
      }
    ],
    "Temporal": [
      {
        "Agents": ["Agent_1", "Agent_2"],
        "DependencyType": "Simultaneous",
        "Constraint": "Agent_1 and Agent_2 move simultaneously."
      }
    ]
  }
}
"""


def build_robobrain_user_prompt(
    scene_state: SceneState,
    previous_subgoals: List[SubgoalPlan],
    feedback: Optional[ConstraintViolationFeedback] = None,
) -> str:
    """Construct the RoboBrain user prompt matching Appendix A input structure."""
    if previous_subgoals:
        prev_lines = []
        for plan in previous_subgoals[-5:]:
            sg_summary = "; ".join(
                f"Agent_{aid + 1}: {sg.description}"
                for aid, sg in sorted(plan.subgoals.items())
            )
            prev_lines.append(f"  Step {plan.step_index}: {sg_summary}")
        prev_str = "\n".join(prev_lines)
    else:
        prev_str = "None (initial step)"

    fb_str = feedback.to_prompt_str() if feedback else "No Constraint Violation Detected."

    return (
        f"## Scene & Current Multi-Agent State\n"
        f"{scene_state.summarize_for_prompt()}\n\n"
        f"## Previous Subgoals (G^pre)\n"
        f"{prev_str}\n\n"
        f"## Constraint Violation Feedback (f^pre)\n"
        f"{fb_str}\n\n"
        f"Generate the next subgoals (G^next), compositional constraints (C), and "
        f"executable motion primitive actions as valid JSON."
    )


# ---------------------------------------------------------------------------
# RoboChecker Prompts (Textual Constraints -> CheckCode / Interface Calls)
# ---------------------------------------------------------------------------

ROBOCHECKER_SYSTEM_PROMPT = """You are RoboChecker, an expert in robotic motion validation responsible for compiling textual compositional constraints into executable CheckCode calls over four Constraint Interfaces:

1. Validate Interaction — VI(Agent_k, "<object>", <contact_point_id_or_label>)
   Verifies that the agent's end-effector interacts at the designated annotated contact point of the target object.
   Example: VI(Agent_2, "camera", "handle1")

2. Validate Direction — VD(Agent_k, "<object>", "<required_orientation>")
   Verifies that the agent's gripper orientation matches the required interaction direction (e.g., "perpendicular", "parallel", "top_down", "horizontal", "aligned").
   Example: VD(Agent_1, "meat", "perpendicular")

3. Validate Spatial Occupancy — VSO(Agent_k) or VSO([Agent_i, Agent_j])
   Verifies using a 5cm 3D voxel occupancy grid that the agent's trajectory does not collide with other agents, scene obstacles, or restricted zones.
   Example: VSO(Agent_2)

4. Validate Scheduling — VS([Agent_i, Agent_j, ...], "<dependency_type>")
   Verifies temporal constraints using 4D dynamic spatio-temporal occupancy.
   dependency_type must be one of: "Sequential", "Simultaneous", "ChronologicalSharing".
   Example: VS([Agent_1, Agent_4], "Sequential")
   Example: VS([Agent_1, Agent_2, Agent_3], "Simultaneous")

5. Validate Height Consistency (optional multi-agent logical check) — VHC([Agent_i, Agent_j])
   Verifies that two collaborating agents maintain consistent gripper height (e.g., lifting a barrier or camera horizontally).
   Example: VHC([Agent_2, Agent_3])

Given the scene state, subgoals, and textual compositional constraints, return ONLY valid JSON:
{
  "calls": [
    {"func": "VI", "args": {"agent_id": "Agent_2", "target_object": "camera", "contact_point": "handle1"}, "source_constraint": "..."},
    {"func": "VD", "args": {"agent_id": "Agent_1", "target_object": "meat", "required_orientation": "perpendicular"}, "source_constraint": "..."},
    {"func": "VSO", "args": {"agent_ids": ["Agent_2"]}, "source_constraint": "..."},
    {"func": "VS", "args": {"agent_ids": ["Agent_1", "Agent_4"], "dependency_type": "Sequential"}, "source_constraint": "..."}
  ]
}
"""


def build_robochecker_user_prompt(
    scene_state: SceneState,
    constraints: CompositionalConstraints,
    subgoal_summary: str = "",
) -> str:
    """Construct the RoboChecker compiler prompt for constraint-aware visual programming."""
    import json

    return (
        f"## Scene Summary\n{scene_state.summarize_for_prompt()}\n\n"
        f"## Current Subgoals\n{subgoal_summary or 'N/A'}\n\n"
        f"## Textual Compositional Constraints (C)\n"
        f"{json.dumps(constraints.to_dict(), indent=2)}\n\n"
        f"Compile all constraints into CheckCode interface calls in JSON format."
    )
