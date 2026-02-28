"""Experiment suite for nav_2d planning: 5 plan_only runs without breakpoint."""
from opentamp.minimal_tamp.core.config import TAMPConfig, PlanningConfig, EnvironmentConfig


def get_suite():
    from opentamp.minimal_tamp.core.experiment import ExperimentSuite

    suite = ExperimentSuite("nav_2d_plan_suite")

    base = TAMPConfig(
        trial_name="nav_2d_plan_only",
        mode="planning",
        seed=42,
    )

    base.env = EnvironmentConfig(
        env_type="nav_2d",
        domain_file="minimal_tamp/nav_2d_domain/nav_2d_meta.json",
        acts_file="minimal_tamp/nav_2d_domain/nav_2d_acts.json",
        problem_file="minimal_tamp/nav_2d_domain/nav_2d_prob.json",
        plan_logic_type="nav_2d",
        rollout_logic_type="test_spec",
        plan_context_type="nav_2d",
    )

    base.planning = PlanningConfig(
        num_plans=5,
        save_gifs=True,
        debug_breakpoint=False,
        metrics=["success_rate", "planning_time", "plan_length"],
    )

    suite.add(base)
    return suite
