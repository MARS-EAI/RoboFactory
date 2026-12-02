"""Unit tests for RoboChecker: Figure 6 CheckCode DSL parser, compiler, safety, and ablations."""

from __future__ import annotations

import json
import unittest

import numpy as np

from robofactory.brain import (
    CallableVLMClient,
    CompositionalConstraints,
    ConstraintConfig,
    MockRoboFactoryEnv,
    MotionPrimitiveExecutor,
    RoboBrain,
    RoboChecker,
    parse_checkcode,
)


class TestRoboChecker(unittest.TestCase):
    def test_parse_paper_figure6_checkcode(self):
        # Exact CheckCode from Figure 6 of the RoboFactory paper!
        fig6_code = '''
        VI(Agent2, camera, "handle1")
        VI(Agent3, camera, "handle2")
        VD(Agent1, meat, "perpendicular")
        VSO(Agent2)
        VSO(Agent3)
        VS([Agent1, Agent4], "Sequential")
        VS([Agent2, Agent4], "Sequential")
        VS([Agent3, Agent4], "Sequential")
        VS([Agent1, Agent2, Agent3], "Simultaneous")
        '''
        prog = parse_checkcode(fig6_code)
        self.assertEqual(len(prog.calls), 9)
        self.assertEqual(prog.calls[0].func, "VI")
        self.assertEqual(prog.calls[0].args["agent_id"], 1)  # Agent2 -> 0-based index 1
        self.assertEqual(prog.calls[0].args["target_object"], "camera")
        self.assertEqual(prog.calls[0].args["contact_point"], "handle1")
        self.assertEqual(prog.calls[-1].func, "VS")
        self.assertEqual(prog.calls[-1].args["agent_ids"], [0, 1, 2])
        self.assertEqual(prog.calls[-1].args["dependency_type"], "Simultaneous")

    def test_checkcode_parser_blocks_unsafe_code(self):
        for bad_code in [
            "__import__('os').system('echo pwned')",
            "import os\nVSO(Agent1)",
            "eval('1+1')",
            "unknown_func(Agent1)",
        ]:
            with self.assertRaises(ValueError):
                parse_checkcode(bad_code)

    def test_paper_json_constraints_compile_and_evaluate(self):
        env = MockRoboFactoryEnv.from_task("TakePhoto")
        env.reset(seed=0)
        scene = env.get_scene_state()

        paper_constraints = CompositionalConstraints.from_paper_json(
            {
                "Logical": [
                    {
                        "Agent": "Agent_1",
                        "Constraint": "Agent_1 should interact with camera handle1.",
                        "target_object": "camera",
                        "contact_point": "handle1",
                    },
                    {
                        "Agent": "Agent_2",
                        "Constraint": "Agent_2 should interact with camera handle2.",
                        "target_object": "camera",
                        "contact_point": "handle2",
                    },
                    {
                        "Agent": "Agent_3",
                        "Constraint": "The gripper of Agent_3 is perpendicular to meat.",
                        "target_object": "meat",
                        "required_orientation": "perpendicular",
                    },
                ],
                "Spatial": [
                    {"Agent": "Agent_1", "Constraint": "Avoid collision between Agent_1 and other Agents."},
                    {"Agent": "Agent_2", "Constraint": "Avoid collision between Agent_2 and other Agents."},
                ],
                "Temporal": [
                    {
                        "Agents": ["Agent_1", "Agent_2", "Agent_3"],
                        "Constraint": "Agent_1, Agent_2 and Agent_3 move at the same time.",
                    },
                    {
                        "Agents": ["Agent_1", "Agent_4"],
                        "Constraint": "Agent_4 must move after Agent_1.",
                    },
                ],
            }
        )

        brain = RoboBrain()
        plan = brain.plan_next(scene, step_index=0)
        executor = MotionPrimitiveExecutor(env=env)
        traj = executor.plan_subgoal(plan, scene)

        checker = RoboChecker()
        val = checker.check(paper_constraints, scene, traj, plan=plan)
        self.assertTrue(val.passed, val.to_feedback().summary)
        rendered = val.check_program.render()
        self.assertIn("VI(", rendered)
        self.assertIn("VD(", rendered)
        self.assertIn("VSO(", rendered)
        self.assertIn("VS(", rendered)

    def test_llm_compiler_integration(self):
        env = MockRoboFactoryEnv.from_task("LiftBarrier")
        env.reset(seed=0)
        scene = env.get_scene_state()

        # Mock LLM returning structured JSON CheckCalls
        def mock_llm(sys_p, usr_p, imgs):
            return json.dumps(
                {
                    "calls": [
                        {"func": "VI", "args": {"agent_id": "Agent_1", "target_object": "barrier", "contact_point": 1}},
                        {"func": "VI", "args": {"agent_id": "Agent_2", "target_object": "barrier", "contact_point": 2}},
                        {"func": "VSO", "args": {"agent_ids": ["Agent_1", "Agent_2"]}},
                        {"func": "VS", "args": {"agent_ids": ["Agent_1", "Agent_2"], "dependency_type": "Simultaneous"}},
                    ]
                }
            )

        checker = RoboChecker(vlm_client=CallableVLMClient(mock_llm), use_llm_compiler=True)
        brain = RoboBrain()
        plan = brain.plan_next(scene, step_index=0)
        traj = MotionPrimitiveExecutor(env=env).plan_subgoal(plan, scene)
        val = checker.check(plan.constraints, scene, traj, plan=plan)
        self.assertTrue(val.passed, val.to_feedback().summary)
        self.assertEqual(len(val.results), 4)

    def test_ablation_config_disables_categories(self):
        env = MockRoboFactoryEnv.from_task("LiftBarrier")
        env.reset(seed=0)
        scene = env.get_scene_state()
        brain = RoboBrain()
        plan = brain.plan_next(scene, step_index=0)
        traj = MotionPrimitiveExecutor(env=env).plan_subgoal(plan, scene)

        cfg_no_spatial_no_temp = ConstraintConfig(enable_logical=True, enable_spatial=False, enable_temporal=False)
        checker = RoboChecker(config=cfg_no_spatial_no_temp)
        val = checker.check(plan.constraints, scene, traj)
        self.assertTrue(all(r.category == "Logical" for r in val.results))
        self.assertGreater(len(val.results), 0)


if __name__ == "__main__":
    unittest.main()
