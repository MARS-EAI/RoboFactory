"""RoboChecker: Compositional Constraint Compiler, CheckCode Parser, and Trajectory Validator.

Implements Section 4.1, Section 4.2, Appendix A, and Figure 6 of the RoboFactory paper:
1. Compiles textual/structured Compositional Constraints C = {C_l, C_s, C_t}
   into an executable ``CheckProgram`` composed of the four Constraint Interfaces:
   - ``VI``  (Validate_Interaction — Logical contact point)
   - ``VD``  (Validate_Direction — Logical gripper orientation)
   - ``VSO`` (Validate_Spatial_Occupancy — Spatial 5cm 3D voxel occupancy)
   - ``VS``  (Validate_Scheduling — Temporal 4D dynamic occupancy & ordering)
   - ``VHC`` (Validate_Height_Consistency — Multi-agent logical height alignment)
2. Supports BOTH:
   - LLM-based constraint-aware visual programming (paper mode via ``BaseVLMClient``)
   - Deterministic rule-based compiler (zero-cost, reproducible, fallback-safe)
   - Safe AST-based parsing of Figure 6 CheckCode strings (no ``eval``/``exec``!).
3. Evaluates candidate trajectories and returns ``ValidationResult`` + structured
   ``ConstraintViolationFeedback`` (``f^pre``) for RoboBrain replanning.
"""

from __future__ import annotations

import ast
import re
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .interfaces.logical import (
    validate_direction,
    validate_height_consistency,
    validate_interaction,
)
from .interfaces.occupancy import DynamicOccupancyModel
from .interfaces.spatial import validate_spatial_occupancy
from .interfaces.temporal import validate_scheduling
from .llm_client import BaseVLMClient
from .prompts import ROBOCHECKER_SYSTEM_PROMPT, build_robochecker_user_prompt
from .schema import (
    AgentTrajectory,
    CheckCall,
    CheckProgram,
    CompositionalConstraints,
    ConstraintConfig,
    InterfaceCheckResult,
    MultiAgentTrajectory,
    SceneState,
    SubgoalPlan,
    ValidationResult,
    normalize_agent_id,
)


# ---------------------------------------------------------------------------
# Safe AST Parser for Figure 6 CheckCode DSL
# ---------------------------------------------------------------------------

_FUNC_ALIASES = {
    "vi": "VI",
    "validate_interaction": "VI",
    "vd": "VD",
    "validate_direction": "VD",
    "vso": "VSO",
    "validate_spatial_occupancy": "VSO",
    "vs": "VS",
    "validate_scheduling": "VS",
    "vhc": "VHC",
    "validate_height_consistency": "VHC",
}


def _ast_node_to_value(node: ast.AST) -> Any:
    """Safely convert a restricted AST literal/identifier node to a Python value."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_ast_node_to_value(elt) for elt in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return -node.operand.value
    raise ValueError(f"Unsupported AST node in CheckCode: {ast.dump(node)}")


def parse_checkcode(code: str) -> CheckProgram:
    """Safely parse paper Figure 6 CheckCode text into a ``CheckProgram``.

    Example input::

        VI(Agent2, camera, "handle1")
        VI(Agent3, camera, "handle2")
        VD(Agent1, steak, "perpendicular")
        VSO(Agent2)
        VS([Agent1, Agent4], "Sequential")
        VS([Agent1, Agent2, Agent3], "Simultaneous")
    """
    # Normalize curly quotes, indentation, and line endings from paper/LLM text
    cleaned = textwrap.dedent(
        code.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    ).strip()
    if not cleaned:
        return CheckProgram(calls=[], raw_code=code)

    tree = ast.parse(cleaned, mode="exec")
    calls: List[CheckCall] = []

    for stmt in tree.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            raise ValueError(f"CheckCode only allows interface function calls; got: {ast.dump(stmt)}")
        call_node = stmt.value
        if not isinstance(call_node.func, ast.Name):
            raise ValueError(f"Unsupported call target in CheckCode: {ast.dump(call_node.func)}")
        raw_name = call_node.func.id
        func = _FUNC_ALIASES.get(raw_name.lower())
        if func is None:
            raise ValueError(
                f"Unknown CheckCode interface '{raw_name}'. Allowed: VI, VD, VSO, VS, VHC."
            )

        pos_args = [_ast_node_to_value(a) for a in call_node.args]
        kw_args = {kw.arg: _ast_node_to_value(kw.value) for kw in call_node.keywords if kw.arg}

        if func == "VI":
            agent_id = normalize_agent_id(kw_args.get("agent_id", pos_args[0]))
            target_obj = str(kw_args.get("target_object", pos_args[1]))
            cp = kw_args.get("contact_point", pos_args[2] if len(pos_args) > 2 else 0)
            calls.append(CheckCall("VI", {"agent_id": agent_id, "target_object": target_obj, "contact_point": cp}))
        elif func == "VD":
            agent_id = normalize_agent_id(kw_args.get("agent_id", pos_args[0]))
            target_obj = str(kw_args.get("target_object", pos_args[1]))
            ori = str(kw_args.get("required_orientation", pos_args[2] if len(pos_args) > 2 else "perpendicular"))
            calls.append(
                CheckCall("VD", {"agent_id": agent_id, "target_object": target_obj, "required_orientation": ori})
            )
        elif func == "VSO":
            raw_a = kw_args.get("agent_ids", kw_args.get("agent_id", pos_args[0]))
            aids = [normalize_agent_id(a) for a in (raw_a if isinstance(raw_a, list) else [raw_a])]
            calls.append(CheckCall("VSO", {"agent_ids": aids}))
        elif func == "VS":
            raw_a = kw_args.get("agent_ids", pos_args[0])
            aids = [normalize_agent_id(a) for a in (raw_a if isinstance(raw_a, list) else [raw_a])]
            dep = str(kw_args.get("dependency_type", pos_args[1] if len(pos_args) > 1 else "Sequential"))
            calls.append(CheckCall("VS", {"agent_ids": aids, "dependency_type": dep}))
        elif func == "VHC":
            raw_a = kw_args.get("agent_ids", pos_args[0])
            aids = [normalize_agent_id(a) for a in (raw_a if isinstance(raw_a, list) else [raw_a])]
            calls.append(CheckCall("VHC", {"agent_ids": aids}))

    return CheckProgram(calls=calls, raw_code=code)


# ---------------------------------------------------------------------------
# RoboChecker Engine
# ---------------------------------------------------------------------------

class RoboChecker:
    """Constraint-aware trajectory validator implementing the four Constraint Interfaces."""

    def __init__(
        self,
        config: Optional[ConstraintConfig] = None,
        vlm_client: Optional[BaseVLMClient] = None,
        use_llm_compiler: bool = False,
    ):
        self.config = config or ConstraintConfig()
        self.vlm_client = vlm_client
        self.use_llm_compiler = bool(use_llm_compiler and vlm_client is not None)

    def _infer_object_from_text(self, text: str, scene_state: SceneState) -> Optional[str]:
        low = text.lower()
        for name in scene_state.objects:
            if name.lower() in low:
                return name
        # Common synonyms (e.g., "steak" -> "meat", "food" -> "meat")
        synonyms = {
            "steak": "meat",
            "food": "meat",
            "lid": "pot",
            "shutter": "camera",
            "handle": "camera",
        }
        for alias, canonical in synonyms.items():
            if alias in low and canonical in scene_state.objects:
                return canonical
        return None

    def _infer_orientation_from_text(self, text: str) -> Optional[str]:
        low = text.lower()
        for kw in ("perpendicular", "top_down", "top-down", "horizontal", "parallel", "vertical", "downward"):
            if kw in low:
                return kw.replace("-", "_")
        return None

    def _infer_contact_from_text(self, text: str) -> Optional[Union[str, int]]:
        low = text.lower()
        for kw in ("shutter", "handle1", "handle2", "lid", "left", "right", "end1", "end2", "top", "side", "target"):
            if kw in low:
                return kw
        m = re.search(r"contact[_\s]*(?:point)?[_\s]*(\d+)", low)
        if m:
            return int(m.group(1))
        return None

    def compile_constraints_deterministic(
        self,
        constraints: CompositionalConstraints,
        scene_state: SceneState,
    ) -> CheckProgram:
        """Deterministically compile ``CompositionalConstraints`` into a ``CheckProgram``."""
        calls: List[CheckCall] = []

        # 1. Logical Constraints (C_l -> VI, VD, VHC)
        if self.config.enable_logical:
            for lc in constraints.logical:
                desc = lc.description
                low = desc.lower()
                agents = lc.agents

                # Multi-agent height consistency
                if lc.constraint_subtype == "height_consistency" or (
                    len(agents) >= 2 and any(k in low for k in ("height", "horizontal", "level"))
                ):
                    calls.append(
                        CheckCall("VHC", {"agent_ids": list(agents)}, source_constraint=desc)
                    )
                    continue

                obj = lc.target_object or self._infer_object_from_text(desc, scene_state)
                ori = lc.required_orientation or self._infer_orientation_from_text(desc)
                cp = lc.contact_point if lc.contact_point is not None else self._infer_contact_from_text(desc)

                emitted = False
                if obj and (lc.constraint_subtype == "interaction" or (lc.constraint_subtype != "direction" and cp is not None)):
                    for aid in agents:
                        calls.append(
                            CheckCall(
                                "VI",
                                {"agent_id": aid, "target_object": obj, "contact_point": cp},
                                source_constraint=desc,
                            )
                        )
                        emitted = True

                if obj and (lc.constraint_subtype == "direction" or (lc.constraint_subtype != "interaction" and ori is not None)):
                    for aid in agents:
                        calls.append(
                            CheckCall(
                                "VD",
                                {
                                    "agent_id": aid,
                                    "target_object": obj,
                                    "required_orientation": ori or "perpendicular",
                                    "contact_point": cp,
                                },
                                source_constraint=desc,
                            )
                        )
                        emitted = True

                if not emitted and obj and agents:
                    for aid in agents:
                        calls.append(
                            CheckCall(
                                "VI",
                                {"agent_id": aid, "target_object": obj, "contact_point": 0},
                                source_constraint=desc,
                            )
                        )

        # 2. Spatial Constraints (C_s -> VSO)
        if self.config.enable_spatial:
            for sc in constraints.spatial:
                aids = sc.agents if sc.agents else sorted(scene_state.agents.keys())
                calls.append(
                    CheckCall(
                        "VSO",
                        {
                            "agent_ids": list(aids),
                            "avoid_agents": sc.avoid_agents,
                            "avoid_objects": sc.avoid_objects,
                            "restricted_zone": sc.restricted_zone,
                        },
                        source_constraint=sc.description,
                    )
                )

        # 3. Temporal Constraints (C_t -> VS)
        if self.config.enable_temporal:
            for tc in constraints.temporal:
                if len(tc.agents) >= 2:
                    calls.append(
                        CheckCall(
                            "VS",
                            {
                                "agent_ids": list(tc.agents),
                                "dependency_type": tc.dependency_type,
                                "sync_height": tc.sync_height,
                            },
                            source_constraint=tc.description,
                        )
                    )

        return CheckProgram(calls=self._dedup_calls(calls))

    @staticmethod
    def _dedup_calls(calls: List[CheckCall]) -> List[CheckCall]:
        seen = set()
        deduped: List[CheckCall] = []
        for c in calls:
            key = c.to_checkcode_str()
            if key not in seen:
                seen.add(key)
                deduped.append(c)
        return deduped

    def compile_constraints_llm(
        self,
        constraints: CompositionalConstraints,
        scene_state: SceneState,
        subgoal_summary: str = "",
    ) -> CheckProgram:
        """Use VLM/LLM to compile textual constraints into CheckCode (Appendix A prompt)."""
        if self.vlm_client is None:
            return self.compile_constraints_deterministic(constraints, scene_state)

        user_prompt = build_robochecker_user_prompt(scene_state, constraints, subgoal_summary)
        try:
            data = self.vlm_client.generate_json(
                system_prompt=ROBOCHECKER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
            calls: List[CheckCall] = []
            for item in data.get("calls", []):
                func = _FUNC_ALIASES.get(str(item.get("func", "")).lower())
                if not func:
                    continue
                if func in ("VI", "VD", "VHC") and not self.config.enable_logical:
                    continue
                if func == "VSO" and not self.config.enable_spatial:
                    continue
                if func == "VS" and not self.config.enable_temporal:
                    continue

                args = dict(item.get("args", {}))
                if "agent_id" in args:
                    args["agent_id"] = normalize_agent_id(args["agent_id"])
                if "agent_ids" in args:
                    raw = args["agent_ids"]
                    args["agent_ids"] = [
                        normalize_agent_id(a) for a in (raw if isinstance(raw, list) else [raw])
                    ]
                calls.append(
                    CheckCall(
                        func=func,
                        args=args,
                        source_constraint=str(item.get("source_constraint", "")),
                    )
                )
            if calls or constraints.is_empty():
                return CheckProgram(calls=self._dedup_calls(calls))
        except Exception:
            pass

        # Safe fallback to deterministic compiler
        return self.compile_constraints_deterministic(constraints, scene_state)

    def compile(
        self,
        constraints: CompositionalConstraints,
        scene_state: SceneState,
        subgoal_summary: str = "",
    ) -> CheckProgram:
        """Compile textual/structured constraints into an executable ``CheckProgram``."""
        if self.use_llm_compiler:
            return self.compile_constraints_llm(constraints, scene_state, subgoal_summary)
        return self.compile_constraints_deterministic(constraints, scene_state)

    def evaluate_program(
        self,
        program: CheckProgram,
        scene_state: SceneState,
        trajectories: Union[MultiAgentTrajectory, Dict[int, AgentTrajectory]],
    ) -> ValidationResult:
        """Execute a ``CheckProgram`` on planned multi-agent trajectories."""
        traj_dict = (
            trajectories.trajectories
            if isinstance(trajectories, MultiAgentTrajectory)
            else trajectories
        )

        # Lazily construct shared 4D DynamicOccupancyModel only if any VSO or VS call needs it
        needs_occupancy = any(c.func in ("VSO", "VS") for c in program.calls)
        occupancy_model: Optional[DynamicOccupancyModel] = None
        if needs_occupancy:
            occupancy_model = DynamicOccupancyModel.from_trajectories(
                scene_state=scene_state,
                trajectories=traj_dict,
                voxel_size=self.config.voxel_size,
                workspace_min=self.config.workspace_min,
                workspace_max=self.config.workspace_max,
                link_spacing=self.config.link_sample_spacing,
                dilation_voxels=int(self.config.collision_margin),
                step_stride=self.config.check_step_stride,
            )

        results: List[InterfaceCheckResult] = []
        for call in program.calls:
            call_str = call.to_checkcode_str()
            if call.func == "VI":
                if not self.config.enable_logical:
                    continue
                res = validate_interaction(
                    agent_id=call.args["agent_id"],
                    target_object=call.args["target_object"],
                    contact_point=call.args.get("contact_point"),
                    scene_state=scene_state,
                    trajectories=traj_dict,
                    config=self.config,
                    call_str=call_str,
                )
            elif call.func == "VD":
                if not self.config.enable_logical:
                    continue
                res = validate_direction(
                    agent_id=call.args["agent_id"],
                    target_object=call.args["target_object"],
                    required_orientation=call.args.get("required_orientation", "perpendicular"),
                    scene_state=scene_state,
                    trajectories=traj_dict,
                    config=self.config,
                    contact_point=call.args.get("contact_point"),
                    call_str=call_str,
                )
            elif call.func == "VHC":
                if not self.config.enable_logical:
                    continue
                res = validate_height_consistency(
                    agent_ids=call.args["agent_ids"],
                    trajectories=traj_dict,
                    config=self.config,
                    call_str=call_str,
                )
            elif call.func == "VSO":
                if not self.config.enable_spatial:
                    continue
                aids = call.args.get("agent_ids")
                if aids is None:
                    aids = [call.args["agent_id"]]
                res = validate_spatial_occupancy(
                    agent_ids=aids,
                    scene_state=scene_state,
                    trajectories=traj_dict,
                    config=self.config,
                    occupancy_model=occupancy_model,
                    avoid_agents=call.args.get("avoid_agents"),
                    avoid_objects=call.args.get("avoid_objects"),
                    restricted_zone=call.args.get("restricted_zone"),
                    call_str=call_str,
                )
            elif call.func == "VS":
                if not self.config.enable_temporal:
                    continue
                res = validate_scheduling(
                    agent_ids=call.args["agent_ids"],
                    dependency_type=call.args["dependency_type"],
                    scene_state=scene_state,
                    trajectories=traj_dict,
                    config=self.config,
                    occupancy_model=occupancy_model,
                    sync_height=bool(call.args.get("sync_height", False)),
                    call_str=call_str,
                )
            else:
                res = InterfaceCheckResult(
                    interface=call.func,
                    category="Unknown",
                    passed=False,
                    reason=f"Unsupported CheckCode interface: {call.func}",
                    call_str=call_str,
                )
            results.append(res)

        all_passed = all(r.passed for r in results)
        return ValidationResult(passed=all_passed, results=results, check_program=program)

    def check(
        self,
        constraints: CompositionalConstraints,
        scene_state: SceneState,
        trajectories: Union[MultiAgentTrajectory, Dict[int, AgentTrajectory]],
        plan: Optional[SubgoalPlan] = None,
    ) -> ValidationResult:
        """Full RoboChecker step: compile constraints -> CheckProgram -> evaluate."""
        subgoal_summary = ""
        if plan is not None:
            subgoal_summary = "; ".join(
                f"Agent_{aid + 1} (phase {sg.phase}): {sg.description}"
                for aid, sg in sorted(plan.subgoals.items())
            )
        program = self.compile(constraints, scene_state, subgoal_summary=subgoal_summary)
        return self.evaluate_program(program, scene_state, trajectories)

    def check_code(
        self,
        checkcode_str: str,
        scene_state: SceneState,
        trajectories: Union[MultiAgentTrajectory, Dict[int, AgentTrajectory]],
    ) -> ValidationResult:
        """Convenience method to directly evaluate a Figure 6 CheckCode string."""
        program = parse_checkcode(checkcode_str)
        return self.evaluate_program(program, scene_state, trajectories)
