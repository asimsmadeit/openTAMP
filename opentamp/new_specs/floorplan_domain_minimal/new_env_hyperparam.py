import opentamp
from opentamp.policy_hooks.custom_agents.rnn_gym_floorplan_agent import RnnGymFloorplanAgent
from opentamp.envs.floorplan_env import FloorplanEnvWrapper
import opentamp.policy_hooks.utils.policy_solver_utils as utils

def refresh_config():
    config = {
        'agent_type': RnnGymFloorplanAgent,
        'gym_env_type': FloorplanEnvWrapper,
        'meta_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_meta.json',
        'acts_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_acts.json',
        'prob_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_prob.json',
        'obs_include': [#utils.LIDAR_ENUM,
                        utils.MJC_SENSOR_ENUM,
                        # utils.START_MJC_SENSOR_ENUM,
                        # utils.MJC_SENSOR_ENUM,
                        # utils.PAST_ANG_ENUM,
                        # utils.PAST_COUNT_ENUM,
                        # utils.PAST_TASK_ENUM,
                        # utils.ANG_ENUM,
                        # utils.PAST_TASK_ARR_ENUM,
                        # utils.ONEHOT_GOAL_ENUM
                        # utils.TASK_ENUM,
                        # utils.END_POSE_ENUM,
                        # #utils.EE_ENUM,
                        # #utils.VEL_ENUM,
                        # utils.THETA_VEC_ENUM,
                        ],

        'prim_obs_include': [
                            #  utils.THETA_VEC_ENUM,
                            utils.MJC_SENSOR_ENUM,
                            # utils.PAST_TARG_ENUM,
                            # utils.PAST_RECUR_ENUM,
                            # utils.PAST_TASK_ENUM,
                            # utils.PAST_TASK_ARR_ENUM,
                            # utils.PAST_MJCOBS_ARR_ENUM,
                            # utils.PAST_VAL_ENUM,
                            # utils.PAST_TARG_ENUM,
                            # utils.ONEHOT_GOAL_ENUM
                             ],

        'sensor_dims': {
            utils.MJC_SENSOR_ENUM: FloorplanEnvWrapper().observation_space.shape[0],
            utils.START_MJC_SENSOR_ENUM: FloorplanEnvWrapper().observation_space.shape[0],
        }
    }

    return config