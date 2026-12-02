"""RoboFactory Closed-Loop Pipeline: RoboBrain <-> Motion Primitives <-> RoboChecker <-> Env.

Implements the complete automated multi-agent data collection loop (Figure 2 of paper):
1. Observe multi-agent scene state ``(O, S)``.
2. ``RoboBrain`` proposes next subgoals ``G^next``, compositional constraints ``C``,
   and primitive actions.
3. ``MotionPrimitiveExecutor`` generates candidate multi-agent trajectories ``traj_1..traj_n``
   in dry-run mode (before touching physics).
4. ``RoboChecker`` compiles ``C`` -> ``CheckCode`` (VI, VD, VSO, VS, VHC) and validates
   the candidate trajectories.
5. If validation fails -> halt/reject trajectory, emit ``ConstraintViolationFeedback`` (``f^pre``),
   and invoke ``RoboBrain`` to replan (up to ``max_replan_attempts``).
6. If validation passes -> execute validated trajectories in the environment and advance
   to the next subgoal until ``plan.done`` or task success.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .primitives import MotionPrimitiveExecutor, extract_scene_state_from_env
from .robobrain import RoboBrain
from .robochecker import RoboChecker
from .schema import (
    ConstraintConfig,
    ConstraintViolationFeedback,
    MultiAgentTrajectory,
    SceneState,
    SubgoalPlan,
    ValidationResult,
)


@dataclass
class StepTrace:
    """Audit record for one subgoal step (including any rejected replan attempts)."""

    step_index: int
    attempt: int
    passed: bool
    checkcode: str
    feedback_summary: str
    phases: List[List[int]]
    planned_steps: int
    reasoning: str = ""
    failed_interfaces: List[str] = field(default_factory=list)


@dataclass
class EpisodeReport:
    """Full metrics and audit log for one RoboBrain + RoboChecker episode."""

    task_name: str
    success: bool
    total_executed_steps: int
    num_subgoal_steps: int
    num_replans: int
    num_violations_caught: int
    aborted: bool = False
    abort_reason: str = ""
    constraint_config: Dict[str, Any] = field(default_factory=dict)
    traces: List[StepTrace] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class RoboFactoryPipeline:
    """Closed-loop orchestrator coupling RoboBrain, RoboChecker, and a RoboFactory environment."""

    def __init__(
        self,
        brain: RoboBrain,
        checker: RoboChecker,
        executor: MotionPrimitiveExecutor,
        config: Optional[ConstraintConfig] = None,
        max_subgoal_steps: int = 12,
        verbose: bool = True,
    ):
        self.brain = brain
        self.checker = checker
        self.executor = executor
        self.config = config or checker.config
        self.max_subgoal_steps = int(max_subgoal_steps)
        self.verbose = verbose

    def run_episode(
        self,
        env: Any,
        task_instruction: str = "",
        seed: Optional[int] = None,
        plan_perturber: Optional[Callable[[int, int, SubgoalPlan, SceneState], SubgoalPlan]] = None,
    ) -> EpisodeReport:
        """Execute a complete closed-loop episode with constraint validation and replanning.

        Args:
            env: Live ManiSkill RoboFactory env or ``MockRoboFactoryEnv``.
            task_instruction: Natural language task goal ``G_global``.
            seed: Optional reset seed.
            plan_perturber: Optional hook ``(step_idx, attempt, plan, scene) -> plan``
                used for fault injection tests (e.g., deliberately introducing a
                collision, desynchronization, or bad contact on attempt 0 to verify
                RoboChecker catches it and RoboBrain repairs it).
        """
        reset_out = env.reset(seed=seed)
        obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out

        history: List[SubgoalPlan] = []
        traces: List[StepTrace] = []
        total_executed_steps = 0
        num_replans = 0
        num_violations_caught = 0
        aborted = False
        abort_reason = ""
        task_name = ""

        for step_idx in range(self.max_subgoal_steps):
            scene_state = extract_scene_state_from_env(env, task_instruction=task_instruction, obs=obs)
            task_name = scene_state.task_name

            feedback: Optional[ConstraintViolationFeedback] = None
            last_failed_plan: Optional[SubgoalPlan] = None
            accepted_plan: Optional[SubgoalPlan] = None
            accepted_traj: Optional[MultiAgentTrajectory] = None

            for attempt in range(self.config.max_replan_attempts + 1):
                plan = self.brain.plan_next(
                    scene_state=scene_state,
                    step_index=step_idx,
                    previous_subgoals=history,
                    feedback=feedback,
                    last_failed_plan=last_failed_plan,
                )

                if plan.done:
                    accepted_plan = plan
                    break

                if plan_perturber is not None:
                    plan = plan_perturber(step_idx, attempt, plan, scene_state)

                ma_traj = self.executor.plan_subgoal(plan, scene_state)
                val: ValidationResult = self.checker.check(
                    constraints=plan.constraints,
                    scene_state=scene_state,
                    trajectories=ma_traj,
                    plan=plan,
                )
                fb = val.to_feedback()
                code_str = val.check_program.render() if val.check_program else ""

                traces.append(
                    StepTrace(
                        step_index=step_idx,
                        attempt=attempt,
                        passed=val.passed,
                        checkcode=code_str,
                        feedback_summary=fb.summary,
                        phases=ma_traj.phases,
                        planned_steps=ma_traj.total_steps,
                        reasoning=plan.reasoning,
                        failed_interfaces=[r.interface for r in val.failed_results],
                    )
                )

                if self.verbose:
                    status = "PASS" if val.passed else "VIOLATION"
                    print(f"[Step {step_idx} | Attempt {attempt}] {status} | phases={ma_traj.phases} | steps={ma_traj.total_steps}")
                    if code_str:
                        print("  CheckCode:\n    " + code_str.replace("\n", "\n    "))
                    if not val.passed:
                        print(f"  Feedback: {fb.summary}")

                if val.passed:
                    accepted_plan = plan
                    accepted_traj = ma_traj
                    break

                num_violations_caught += len(val.failed_results)
                num_replans += 1
                feedback = fb
                last_failed_plan = plan

            if accepted_plan is None:
                aborted = True
                abort_reason = (
                    f"Exceeded max_replan_attempts ({self.config.max_replan_attempts}) at step {step_idx}. "
                    f"Last feedback: {feedback.summary if feedback else 'unknown'}"
                )
                break

            if accepted_plan.done:
                break

            assert accepted_traj is not None
            exec_res = self.executor.execute_trajectory(accepted_traj, accepted_plan)
            total_executed_steps += int(exec_res.get("executed_steps", accepted_traj.total_steps))
            history.append(accepted_plan)

            # Check if environment already reports success
            if hasattr(env, "evaluate"):
                eval_out = env.evaluate()
                suc = eval_out.get("success", False)
                if hasattr(suc, "item"):
                    suc = bool(suc.item())
                if suc:
                    break

        # Final task evaluation
        final_success = False
        if not aborted and hasattr(env, "evaluate"):
            eval_out = env.evaluate()
            suc = eval_out.get("success", False)
            final_success = bool(suc.item()) if hasattr(suc, "item") else bool(suc)

        return EpisodeReport(
            task_name=task_name,
            success=final_success,
            total_executed_steps=total_executed_steps,
            num_subgoal_steps=len(history),
            num_replans=num_replans,
            num_violations_caught=num_violations_caught,
            aborted=aborted,
            abort_reason=abort_reason,
            constraint_config={
                "enable_logical": self.config.enable_logical,
                "enable_spatial": self.config.enable_spatial,
                "enable_temporal": self.config.enable_temporal,
                "voxel_size": self.config.voxel_size,
            },
            traces=traces,
        )
