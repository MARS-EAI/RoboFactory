"""End-to-end closed-loop tests for RoboBrain + RoboChecker + RoboFactoryPipeline.

Verifies:
1. Full multi-agent task execution across 5 RoboFactory tasks (2, 3, and 4 agents).
2. Fault injection -> RoboChecker detects violation -> RoboBrain replans -> task succeeds!
   (Covers all 4 interfaces: VSO collision, VS desync, VI contact error, VS sequential order).
3. VLM client closed-loop replanning (mock VLM receives RoboChecker feedback and fixes plan).
4. Ablation study check: Temporal constraints shorten episode length (Paper Table 5).
"""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from robofactory.brain import (
    CallableVLMClient,
    ConstraintConfig,
    MockRoboFactoryEnv,
    MotionPrimitiveExecutor,
    PrimitiveAction,
    RoboBrain,
    RoboChecker,
    RoboFactoryPipeline,
)


class TestRoboBrainPipeline(unittest.TestCase):
    def _run_task(self, task_name: str, cfg=None, perturber=None, seed: int = 0):
        cfg = cfg or ConstraintConfig()
        env = MockRoboFactoryEnv.from_task(task_name)
        brain = RoboBrain(config=cfg)
        checker = RoboChecker(config=cfg)
        executor = MotionPrimitiveExecutor(env=env)
        pipeline = RoboFactoryPipeline(brain=brain, checker=checker, executor=executor, config=cfg, verbose=False)
        return pipeline.run_episode(env=env, seed=seed, plan_perturber=perturber)

    def test_all_benchmark_tasks_succeed(self):
        for task in [
            "LiftBarrier",
            "PlaceFood",
            "TwoRobotsStackCube",
            "ThreeRobotsStackCube",
            "TakePhoto",
        ]:
            with self.subTest(task=task):
                report = self._run_task(task)
                self.assertTrue(report.success, f"{task} failed: {report.abort_reason}")
                self.assertFalse(report.aborted)
                self.assertEqual(report.num_violations_caught, 0)
                self.assertGreater(report.total_executed_steps, 0)

    def test_closed_loop_recovery_from_injected_spatial_collision(self):
        # Inject an explicit collision on step 0 attempt 0 in PlaceFood
        def inject_collision(step_idx, attempt, plan, scene):
            if step_idx == 0 and attempt == 0:
                bad = deepcopy(plan)
                # Drive both Agent_1 and Agent_2 to the same midpoint in phase 0
                mid = [0.0, 0.0, 0.25, 0.0, 1.0, 0.0, 0.0]
                bad.subgoals[0].actions = [PrimitiveAction("move_to_pose", 0, {"pose": mid})]
                bad.subgoals[1].actions = [PrimitiveAction("move_to_pose", 1, {"pose": mid})]
                bad.subgoals[0].phase = 0
                bad.subgoals[1].phase = 0
                # Remove simultaneous constraint so VSO staggering can legally resolve the collision
                bad.constraints.temporal = []
                bad.constraints.logical = []
                return bad
            return plan

        report = self._run_task("PlaceFood", perturber=inject_collision)
        self.assertGreaterEqual(report.num_violations_caught, 1)
        self.assertGreaterEqual(report.num_replans, 1)
        self.assertIn("VSO", report.traces[0].failed_interfaces)
        self.assertTrue(report.traces[1].passed)

    def test_closed_loop_recovery_from_lift_barrier_desync(self):
        # Inject desynchronization on LiftBarrier step 1 (lift step) attempt 0
        def inject_desync(step_idx, attempt, plan, scene):
            if step_idx == 1 and attempt == 0:
                bad = deepcopy(plan)
                bad.subgoals[0].phase = 0
                bad.subgoals[1].phase = 1  # Out of sync!
                return bad
            return plan

        report = self._run_task("LiftBarrier", perturber=inject_desync)
        self.assertTrue(report.success)
        self.assertGreaterEqual(report.num_replans, 1)
        # Step 1 attempt 0 must have been caught by VS and/or VHC
        step1_traces = [t for t in report.traces if t.step_index == 1]
        self.assertFalse(step1_traces[0].passed)
        self.assertTrue(any(iface in ("VS", "VHC") for iface in step1_traces[0].failed_interfaces))
        self.assertTrue(step1_traces[1].passed)

    def test_closed_loop_recovery_from_wrong_contact_point(self):
        # Inject wrong contact offset on TakePhoto step 0 attempt 0
        def inject_wrong_contact(step_idx, attempt, plan, scene):
            if step_idx == 0 and attempt == 0:
                bad = deepcopy(plan)
                bad.subgoals[0].actions[0].params["offset"] = [0.25, 0.25, 0.0]
                return bad
            return plan

        report = self._run_task("TakePhoto", perturber=inject_wrong_contact)
        self.assertTrue(report.success)
        self.assertGreaterEqual(report.num_replans, 1)
        self.assertIn("VI", report.traces[0].failed_interfaces)
        self.assertTrue(report.traces[1].passed)

    def test_closed_loop_recovery_from_wrong_stack_order(self):
        # Inject simultaneous stacking on ThreeRobotsStackCube step 1 (violating Sequential order!)
        def inject_wrong_order(step_idx, attempt, plan, scene):
            if step_idx == 1 and attempt == 0:
                bad = deepcopy(plan)
                for sg in bad.subgoals.values():
                    sg.phase = 0
                return bad
            return plan

        report = self._run_task("ThreeRobotsStackCube", perturber=inject_wrong_order)
        self.assertTrue(report.success)
        self.assertGreaterEqual(report.num_replans, 1)
        step1_traces = [t for t in report.traces if t.step_index == 1]
        self.assertFalse(step1_traces[0].passed)
        self.assertIn("VS", step1_traces[0].failed_interfaces)
        self.assertTrue(step1_traces[-1].passed)

    def test_vlm_backend_receives_feedback_and_replans(self):
        """Verify Equation (1): VLM receives f^pre violation feedback and fixes its JSON plan."""
        calls = []

        def mock_vlm(system_prompt: str, user_prompt: str, images):
            calls.append(user_prompt)
            # First call: intentionally output desynchronized lift phases (phase 0 vs phase 1)
            if len(calls) == 1:
                return json.dumps(
                    {
                        "done": False,
                        "reasoning": "Initial grasp attempt (with intentional bad contact offset).",
                        "Subgoals": {
                            "Agent_1": {
                                "description": "Grasp barrier end 1",
                                "phase": 0,
                                "actions": [
                                    {"primitive": "move_to_contact", "params": {"object": "barrier", "contact_id": 1, "offset": [0.3, 0.0, 0.0]}},
                                    {"primitive": "close_gripper", "params": {}},
                                ],
                            },
                            "Agent_2": {
                                "description": "Grasp barrier end 2",
                                "phase": 0,
                                "actions": [
                                    {"primitive": "move_to_contact", "params": {"object": "barrier", "contact_id": 2}},
                                    {"primitive": "close_gripper", "params": {}},
                                ],
                            },
                        },
                        "Constraints": {
                            "Logical": [
                                {"Agent": "Agent_1", "Constraint": "Grasp barrier contact 1.", "target_object": "barrier", "contact_point": 1, "subtype": "interaction"},
                                {"Agent": "Agent_2", "Constraint": "Grasp barrier contact 2.", "target_object": "barrier", "contact_point": 2, "subtype": "interaction"},
                            ],
                            "Spatial": [{"Agents": ["Agent_1", "Agent_2"], "Constraint": "Avoid collisions."}],
                            "Temporal": [{"Agents": ["Agent_1", "Agent_2"], "DependencyType": "Simultaneous", "Constraint": "Move together."}],
                        },
                    }
                )
            # Second call: VLM sees VI violation in user_prompt and corrects offset to 0
            if len(calls) == 2:
                assert "Contact point mismatch" in user_prompt, f"Expected VI feedback in prompt, got:\n{user_prompt}"
                return json.dumps(
                    {
                        "done": False,
                        "reasoning": "Fixed Agent_1 contact offset based on RoboChecker feedback.",
                        "Subgoals": {
                            "Agent_1": {
                                "description": "Grasp barrier end 1 accurately",
                                "phase": 0,
                                "actions": [
                                    {"primitive": "move_to_contact", "params": {"object": "barrier", "contact_id": 1}},
                                    {"primitive": "close_gripper", "params": {}},
                                ],
                            },
                            "Agent_2": {
                                "description": "Grasp barrier end 2 accurately",
                                "phase": 0,
                                "actions": [
                                    {"primitive": "move_to_contact", "params": {"object": "barrier", "contact_id": 2}},
                                    {"primitive": "close_gripper", "params": {}},
                                ],
                            },
                        },
                        "Constraints": {
                            "Logical": [
                                {"Agent": "Agent_1", "Constraint": "Grasp barrier contact 1.", "target_object": "barrier", "contact_point": 1, "subtype": "interaction"},
                                {"Agent": "Agent_2", "Constraint": "Grasp barrier contact 2.", "target_object": "barrier", "contact_point": 2, "subtype": "interaction"},
                            ],
                            "Spatial": [{"Agents": ["Agent_1", "Agent_2"], "Constraint": "Avoid collisions."}],
                            "Temporal": [{"Agents": ["Agent_1", "Agent_2"], "DependencyType": "Simultaneous", "Constraint": "Move together."}],
                        },
                    }
                )
            # Third call: Lift barrier simultaneously
            if len(calls) == 3:
                return json.dumps(
                    {
                        "done": False,
                        "reasoning": "Lift barrier together by 0.2m.",
                        "Subgoals": {
                            "Agent_1": {"description": "Lift barrier end 1", "phase": 0, "actions": [{"primitive": "move_relative", "params": {"delta": [0, 0, 0.2], "object": "barrier"}}]},
                            "Agent_2": {"description": "Lift barrier end 2", "phase": 0, "actions": [{"primitive": "move_relative", "params": {"delta": [0, 0, 0.2], "object": "barrier"}}]},
                        },
                        "Constraints": {
                            "Logical": [{"Agents": ["Agent_1", "Agent_2"], "Constraint": "Keep gripper height consistent.", "subtype": "height_consistency"}],
                            "Spatial": [{"Agents": ["Agent_1", "Agent_2"], "Constraint": "Avoid collisions."}],
                            "Temporal": [{"Agents": ["Agent_1", "Agent_2"], "DependencyType": "Simultaneous", "Constraint": "Lift simultaneously.", "sync_height": True}],
                        },
                    }
                )
            return json.dumps({"done": True, "reasoning": "Done.", "Subgoals": {}, "Constraints": {}})

        env = MockRoboFactoryEnv.from_task("LiftBarrier")
        vlm = CallableVLMClient(mock_vlm)
        cfg = ConstraintConfig()
        pipeline = RoboFactoryPipeline(
            brain=RoboBrain(vlm_client=vlm, config=cfg),
            checker=RoboChecker(config=cfg),
            executor=MotionPrimitiveExecutor(env=env),
            config=cfg,
            verbose=False,
        )
        report = pipeline.run_episode(env=env, seed=0)
        self.assertTrue(report.success)
        self.assertEqual(report.num_replans, 1)
        self.assertGreaterEqual(len(calls), 3)

    def test_temporal_constraints_reduce_episode_length_ablation(self):
        """Reproduces Paper Table 5 insight: temporal constraints enable parallelism and shorten episodes."""
        rep_with_temp = self._run_task(
            "ThreeRobotsStackCube",
            cfg=ConstraintConfig(enable_logical=True, enable_spatial=True, enable_temporal=True),
        )
        rep_no_temp = self._run_task(
            "ThreeRobotsStackCube",
            cfg=ConstraintConfig(enable_logical=True, enable_spatial=True, enable_temporal=False),
        )
        self.assertTrue(rep_with_temp.success)
        self.assertTrue(rep_no_temp.success)
        self.assertLess(rep_with_temp.total_executed_steps, rep_no_temp.total_executed_steps)


if __name__ == "__main__":
    unittest.main()
