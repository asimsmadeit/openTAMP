"""Experiment suite for nav_2d belief (searching) domain: plan_only with unseen target."""
from opentamp.minimal_tamp.core.config import TAMPConfig, PlanningConfig, EnvironmentConfig


def get_suite():
    from opentamp.minimal_tamp.core.experiment import ExperimentSuite

    suite = ExperimentSuite("nav_2d_belief_plan_suite")

    base = TAMPConfig(
        trial_name="nav_2d_belief_plan_only",
        mode="planning",
        seed=42,
    )

    base.env = EnvironmentConfig(
        env_type="nav_2d_3to6_wall_avoid",
        domain_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_meta.json",
        acts_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_acts.json",
        problem_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_prob.json",
        plan_logic_type="nav_2d_belief",
        rollout_logic_type="test_spec",
        plan_context_type="nav_2d_belief",
        img_obs_size=128,
    )

    base.planning = PlanningConfig(
        num_plans=20,
        save_gifs=True,
        debug_breakpoint=False,
        metrics=["success_rate", "planning_time", "plan_length"],
    )

    suite.add(base)
    return suite
