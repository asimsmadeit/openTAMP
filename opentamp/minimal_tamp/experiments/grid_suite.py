from opentamp.minimal_tamp.core.config import TAMPConfig, EnvironmentConfig, TrainingConfig, RolloutConfig
from opentamp.minimal_tamp.core.experiment import ExperimentSuite
from opentamp.minimal_tamp.model_utils import (
    ImagePairVecFusionLSTMNetCrossEntropy,
    ImagePairVecFusionLSTMNetMSE,
    ImagePairVecFusionMLPNetMSE
)

def get_suite():
    suite = ExperimentSuite("grid_suite")
    
    config = TAMPConfig(
        trial_name="sample_grid_belief_maxpool_longrun",
        mode="full",
        num_plan_servers=16,
        num_rollout_servers=8,
        time_before_train=25 * 60,
        time_before_rollout=30 * 60,
        time_before_feedback=35 * 60,
        total_run_time=180 * 60,
        recur_hl=True,
        separate_hl_param=True,
        img_prefix=3 * 64 * 64 * 2,
        use_cuda=True,
        num_gpus=2
    )
    
    config.env = EnvironmentConfig(
        env_type="tworoom",
        domain_file="minimal_tamp/sample_belief_domain_tworoom/sample_belief_meta.json",
        acts_file="minimal_tamp/sample_belief_domain_tworoom/sample_belief_acts.json",
        problem_file="minimal_tamp/sample_belief_domain_tworoom/sample_belief_prob.json"
    )
    
    config.training = TrainingConfig(
        batch_size=64,
        batch_size_recur=8,
        learning_rate=1e-5,
        vararg_config=[4, 2]
    )
    
    config.rollout = RolloutConfig(
        num_rollouts=20
    )
    
    # Models
    config.model_dict = {
        'hl': ImagePairVecFusionLSTMNetCrossEntropy((3, 64, 64), 8, 6, action_count=4, param_count=2, task_change_dim=0),
        'hl_param_navigate_to_vantage_and_observe': ImagePairVecFusionLSTMNetMSE((3, 64, 64), 8, 2, task_change_dim=0),
        'hl_param_navigate_to_found_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 8, 2),
        'hl_param_navigate_to_unfound_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 8, 2),
        'hl_param_navigate_to_other_room': ImagePairVecFusionLSTMNetMSE((3, 64, 64), 8, 2, task_change_dim=0),
        'navigate_to_vantage_and_observe': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
        'navigate_to_found_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
        'navigate_to_unfound_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
        'navigate_to_other_room': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
    }
    
    suite.add(config)
    return suite
