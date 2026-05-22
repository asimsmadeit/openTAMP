"""Experiment suite for code domain planning: mock end-to-end runs.

Usage:
    python -m opentamp.minimal_tamp.main --suite code_plan_suite
"""
from opentamp.minimal_tamp.core.config import TAMPConfig, PlanningConfig, EnvironmentConfig


def get_suite():
    from opentamp.minimal_tamp.core.experiment import ExperimentSuite

    suite = ExperimentSuite("code_plan_suite")

    base = TAMPConfig(
        trial_name="code_swebench_lite",
        mode="planning",
        seed=42,
        num_plan_servers=1,
        num_rollout_servers=0,
        num_gpus=0,
        use_cuda=False,
        total_run_time=3600.0,
    )

    base.env = EnvironmentConfig(
        env_type="code",
        domain_file="opentamp/minimal_tamp/code_domain/code_meta.json",
        acts_file="opentamp/minimal_tamp/code_domain/code_acts.json",
        problem_file="opentamp/minimal_tamp/code_domain/code_prob.json",
        plan_logic_type="code",
        rollout_logic_type="code",
        plan_context_type="code",
        task_loader_type="code_swebench",
        dataset_name="mock",
        dataset_split="test",
        dataset_limit=5,
    )

    base.planning = PlanningConfig(
        num_plans=5,
        save_gifs=False,
        debug_breakpoint=False,
        planner_strategy="fixed_sequence",
        fixed_action_sequence=[
            {"name": "localize", "args": ["code_repo", "target_file"]},
            {"name": "repair", "args": ["code_repo", "target_file", "patch0"]},
            {"name": "validate", "args": ["code_repo"]},
        ],
        metrics=["success_rate", "planning_time", "plan_length"],
    )

    suite.add(base)
    return suite
