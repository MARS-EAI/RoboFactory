"""CLI entry point to run and verify RoboBrain + RoboChecker on RoboFactory tasks.

Examples:
    # Offline verification using the built-in kinematic mock simulator (no SAPIEN needed):
    python -m robofactory.brain.run --task TakePhoto --mock --inject-fault collision

    # Run with an OpenAI-compatible VLM (GPT-4o, Qwen-VL, DeepSeek, etc.):
    OPENAI_API_KEY=... python -m robofactory.brain.run --task LiftBarrier --mock --backend openai --model gpt-4o

    # Run on a live ManiSkill RoboFactory environment (Linux/GPU):
    python -m robofactory.brain.run --config robofactory/configs/table/lift_barrier.yaml --backend openai --model gpt-4o
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from typing import Optional

from .llm_client import BaseVLMClient, OpenAICompatibleVLMClient
from .mock_env import MockRoboFactoryEnv
from .pipeline import RoboFactoryPipeline
from .primitives import MotionPrimitiveExecutor
from .robobrain import RoboBrain
from .robochecker import RoboChecker
from .schema import ConstraintConfig, PrimitiveAction, SceneState, SubgoalPlan


def _make_fault_injector(fault_type: str):
    """Create a fault injector on attempt 0 to demonstrate RoboChecker detection + RoboBrain recovery."""
    def injector(step_idx: int, attempt: int, plan: SubgoalPlan, scene: SceneState) -> SubgoalPlan:
        if attempt > 0:
            return plan
        bad = deepcopy(plan)
        if fault_type == "collision" and step_idx == 0 and len(bad.subgoals) >= 2:
            # Force Agent_2 to move directly into Agent_1's workspace in the same phase
            a0_target = scene.agents[0].tcp_pose.copy()
            a0_target[:3] = scene.agents[0].base_pose[:3] + [0.0, 0.25, 0.35]
            bad.subgoals[0].actions = [PrimitiveAction("move_to_pose", 0, {"pose": a0_target.tolist()})]
            bad.subgoals[1].actions = [PrimitiveAction("move_to_pose", 1, {"pose": a0_target.tolist()})]
            bad.subgoals[0].phase = 0
            bad.subgoals[1].phase = 0
        elif fault_type == "desync" and step_idx == 1 and len(bad.subgoals) >= 2:
            # Force simultaneous lifters into different phases
            bad.subgoals[0].phase = 0
            bad.subgoals[1].phase = 1
        elif fault_type == "wrong_contact" and step_idx == 0:
            # Offset Agent_1's grasp pose far away from the annotated contact point
            for act in bad.subgoals[0].actions:
                if act.primitive == "move_to_contact":
                    act.params["offset"] = [0.25, 0.25, 0.0]
        elif fault_type == "wrong_order" and step_idx == 1 and len(bad.subgoals) >= 2:
            # Put all sequential agents into phase 0 simultaneously
            for sg in bad.subgoals.values():
                sg.phase = 0
        return bad
    return injector


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RoboBrain + RoboChecker closed-loop pipeline.")
    p.add_argument("--task", type=str, default="TakePhoto", help="Task name (e.g., LiftBarrier, PlaceFood, TakePhoto, TwoRobotsStackCube, ThreeRobotsStackCube)")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config path under robofactory/configs/")
    p.add_argument("--mock", action="store_true", help="Use standalone kinematic MockRoboFactoryEnv (no ManiSkill/SAPIEN needed)")
    p.add_argument("--backend", choices=["heuristic", "openai"], default="heuristic", help="Planner backend")
    p.add_argument("--model", type=str, default="gpt-4o", help="VLM/LLM model name when --backend openai")
    p.add_argument("--llm-checker", action="store_true", help="Also use LLM to compile RoboChecker CheckCode")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--voxel-size", type=float, default=0.05, help="3D occupancy voxel size in meters (paper default: 0.05)")
    p.add_argument("--no-logical", action="store_true", help="Ablation: disable logical constraints (C_l)")
    p.add_argument("--no-spatial", action="store_true", help="Ablation: disable spatial constraints (C_s)")
    p.add_argument("--no-temporal", action="store_true", help="Ablation: disable temporal constraints (C_t)")
    p.add_argument(
        "--inject-fault",
        choices=["none", "collision", "desync", "wrong_contact", "wrong_order"],
        default="none",
        help="Deliberately inject a fault on attempt 0 to verify RoboChecker + RoboBrain recovery",
    )
    p.add_argument("--json-out", type=str, default=None, help="Optional path to save EpisodeReport JSON")
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    cfg = ConstraintConfig(
        enable_logical=not args.no_logical,
        enable_spatial=not args.no_spatial,
        enable_temporal=not args.no_temporal,
        voxel_size=args.voxel_size,
    )

    vlm: Optional[BaseVLMClient] = None
    if args.backend == "openai":
        vlm = OpenAICompatibleVLMClient(model=args.model)

    brain = RoboBrain(vlm_client=vlm, config=cfg)
    checker = RoboChecker(config=cfg, vlm_client=vlm, use_llm_compiler=args.llm_checker)

    if args.mock:
        env = MockRoboFactoryEnv.from_task(args.task, config_path=args.config)
        executor = MotionPrimitiveExecutor(env=env)
    else:
        import gymnasium as gym
        import yaml
        from robofactory.planner.motionplanner import PandaArmMotionPlanningSolver

        env_id = f"{args.task}-rf" if not args.task.endswith("-rf") else args.task
        if args.config:
            with open(args.config, "r", encoding="utf-8") as f:
                ycfg = yaml.safe_load(f)
                env_id = ycfg["task_name"] + "-rf"
        env = gym.make(
            env_id,
            config=args.config,
            obs_mode="rgb+depth",
            control_mode="pd_joint_pos",
            render_mode="rgb_array",
            sim_backend="cpu",
        )
        env.reset(seed=args.seed)
        base_env = env.unwrapped
        is_ma = hasattr(base_env.agent, "agents")
        base_poses = [ag.robot.pose for ag in base_env.agent.agents] if is_ma else base_env.agent.robot.pose
        planner = PandaArmMotionPlanningSolver(
            env,
            debug=False,
            vis=False,
            base_pose=base_poses,
            visualize_target_grasp_pose=False,
            print_env_info=False,
            is_multi_agent=is_ma,
        )
        executor = MotionPrimitiveExecutor(env=env, planner=planner)

    pipeline = RoboFactoryPipeline(brain=brain, checker=checker, executor=executor, config=cfg, verbose=True)
    perturber = _make_fault_injector(args.inject_fault) if args.inject_fault != "none" else None
    report = pipeline.run_episode(env=env, seed=args.seed, plan_perturber=perturber)

    print("\n=== Episode Report ===")
    print(f"Task:              {report.task_name}")
    print(f"Success:           {report.success}")
    print(f"Executed steps:    {report.total_executed_steps}")
    print(f"Subgoal steps:     {report.num_subgoal_steps}")
    print(f"Violations caught: {report.num_violations_caught}")
    print(f"Replans performed: {report.num_replans}")
    if report.aborted:
        print(f"Aborted:           {report.abort_reason}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            f.write(report.to_json())
        print(f"Saved JSON report to {args.json_out}")

    return 0 if report.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
