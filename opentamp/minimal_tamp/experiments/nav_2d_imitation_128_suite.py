"""
Experiment suite for nav_2d_belief imitation learning at 128x128 image resolution.
Same as nav_2d_imitation_suite but with img_size=128, img_prefix=3*128*128*2, and (3,128,128) model shapes.
"""
from opentamp.minimal_tamp.core.config import (
    TAMPConfig,
    EnvironmentConfig,
    TrainingConfig,
    RolloutConfig,
)
from opentamp.minimal_tamp.core.experiment import ExperimentSuite
from opentamp.minimal_tamp.model_utils import (
    ImagePairVecFusionLSTMNetFlatCrossEntropy,
    ImagePairVecFusionLSTMNetFlatMSE,
    ImagePairVecFusionMLPNetMSE,
    ImagePairVecFusionLSTMNetCrossEntropy,
    ImagePairVecFusionLSTMNetMSE
)


def get_suite():
    suite = ExperimentSuite("nav_2d_imitation_128_suite")

    config = TAMPConfig(
        trial_name="nav_2d_belief_imitation_128",
        mode="full",
        num_plan_servers=32,
        num_rollout_servers=8,
        time_before_train=30 * 60,
        time_before_rollout=40 * 60,
        time_before_feedback=45 * 60,
        total_run_time=240 * 60,
        recur_hl=True,
        separate_hl_param=True,
        img_prefix=3 * 128 * 128 * 2,
        use_cuda=True,
        num_gpus=2,
    )

    config.env = EnvironmentConfig(
        env_type="nav_2d_wall_avoid",
        domain_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_meta.json",
        acts_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_acts.json",
        problem_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_prob.json",
        plan_logic_type="nav_2d_belief",
        rollout_logic_type="nav_2d_belief",
        plan_context_type="nav_2d_belief",
        img_obs_size=128,
    )

    config.training = TrainingConfig(
        batch_size=16,
        batch_size_recur=4,
        learning_rate=1e-5,
        vararg_config=[3, 5, 2],  # action, object, task_change
        buffer_size_recur=500,
        buffer_size=20000,
        trajectory_buffer_size=100,
    )

    config.rollout = RolloutConfig(num_rollouts=20)

    # vec_dim=11: onehot(3 acts) + task_param(2) + task_object(5) + task_change(1)
    config.model_dict = {
        "hl": ImagePairVecFusionLSTMNetCrossEntropy(
            (3, 128, 128), 11, 10, action_count=3, param_count=2
        ),
        "hl_param_nav_to_targ_and_observe": ImagePairVecFusionLSTMNetMSE((3, 128, 128), 11, 2),
        "hl_param_nav_to_certain_targ": ImagePairVecFusionLSTMNetMSE((3, 128, 128), 11, 2),
        "hl_param_navigate_to_other_room": ImagePairVecFusionLSTMNetMSE((3, 128, 128), 11, 2),
        "nav_to_targ_and_observe": ImagePairVecFusionMLPNetMSE((3, 128, 128), 2, 2),
        "nav_to_certain_targ": ImagePairVecFusionMLPNetMSE((3, 128, 128), 2, 2),
        "navigate_to_other_room": ImagePairVecFusionMLPNetMSE((3, 128, 128), 2, 2),
    }

    suite.add(config)
    return suite
