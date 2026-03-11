"""
Experiment suite for nav_2d_belief imitation learning (full TAMP: plan, train, rollout).
Uses Nav2DBeliefCustomPlanLogic, Nav2DBeliefCustomRolloutLogic, Nav2DRoomsEnv.
- Task params: relative distance travelled through an action (displacement per step)
- Task object select: one-hot (zeros for non-room-change); door one-hot (top-left clockwise
  in current room) for navigate_to_other_room
"""
from opentamp.minimal_tamp.core.config import (
    TAMPConfig,
    EnvironmentConfig,
    TrainingConfig,
    RolloutConfig,
)
from opentamp.minimal_tamp.core.experiment import ExperimentSuite
from opentamp.minimal_tamp.model_utils import (
    ImagePairVecFusionLSTMNetCrossEntropy,
    ImagePairVecFusionLSTMNetMSE,
    ImagePairVecFusionLSTMNetFlatCrossEntropy,
    ImagePairVecFusionLSTMNetFlatMSE,
    ImagePairVecFusionMLPNetMSE,
)


def get_suite():
    suite = ExperimentSuite("nav_2d_imitation_suite")

    config = TAMPConfig(
        trial_name="nav_2d_belief_imitation",
        mode="full",
        num_plan_servers=8,
        num_rollout_servers=16,
        time_before_train=35 * 60,
        time_before_rollout=45 * 60,
        time_before_feedback=60 * 60,
        total_run_time=150 * 60,
        recur_hl=True,
        separate_hl_param=True,
        img_prefix=3 * 64 * 64 * 2,
        use_cuda=True,
        num_gpus=2,
    )

    config.env = EnvironmentConfig(
        env_type="nav_2d",
        domain_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_meta.json",
        acts_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_acts.json",
        problem_file="minimal_tamp/nav_2d_domain_belief/nav_2d_belief_prob.json",
        plan_logic_type="nav_2d_belief",
        rollout_logic_type="nav_2d_belief",
        plan_context_type="nav_2d_belief",
    )

    config.training = TrainingConfig(
        batch_size=16,
        batch_size_recur=4,
        learning_rate=1e-5,
        vararg_config=[3, 5, 2],  # action, object, task_change
        buffer_size_recur=1000,
        buffer_size=40000,
        trajectory_buffer_size=100,
    )

    config.rollout = RolloutConfig(num_rollouts=20)

    # vec_dim=11: onehot(3 acts) + task_param(2) + task_object(5) + task_change(1)
    # LL vec_dim=2: task_param (displacement) only
    # HL output_dim=11: vararg_config [3,5,2] → 3 action logits + 5 task-object logits + 2 task_change
    config.model_dict = {
        "hl": ImagePairVecFusionLSTMNetFlatCrossEntropy(
            (3, 64, 64), 11, 11, action_count=3, param_count=2
        ),
        "hl_param_nav_to_targ_and_observe": ImagePairVecFusionLSTMNetFlatMSE((3, 64, 64), 11, 2),
        "hl_param_nav_to_certain_targ": ImagePairVecFusionLSTMNetFlatMSE((3, 64, 64), 11, 2),
        "hl_param_navigate_to_other_room": ImagePairVecFusionLSTMNetFlatMSE((3, 64, 64), 11, 2),
        "nav_to_targ_and_observe": ImagePairVecFusionMLPNetMSE((3, 64, 64), 2, 2),
        "nav_to_certain_targ": ImagePairVecFusionMLPNetMSE((3, 64, 64), 2, 2),
        "navigate_to_other_room": ImagePairVecFusionMLPNetMSE((3, 64, 64), 2, 2),
    }

    suite.add(config)
    return suite
