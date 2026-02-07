from opentamp.minimal_tamp.core.config import TAMPConfig, PlanningConfig
from opentamp.minimal_tamp.core.experiment import ExperimentSuite

def get_suite():
    suite = ExperimentSuite("debug_suite")
    
    # Base Config for Planning Debug
    base = TAMPConfig(
        trial_name="debug_planning",
        mode="planning",
        seed=42
    )
    base.env.env_type = "tworoom"
    
    # Configure Planning Phase
    base.planning = PlanningConfig(
        num_plans=5,
        save_gifs=True,
        metrics=["success_rate", "planning_time", "plan_length"]
    )
    
    suite.add(base)
    return suite
