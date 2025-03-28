import opentamp
from opentamp.policy_hooks.custom_agents.rnn_gym_floorplan_agent import RnnGymFloorplanAgent
from opentamp.envs.floorplan_env import FloorplanEnvWrapper
import opentamp.policy_hooks.utils.policy_solver_utils as utils
from opentamp.policy_hooks.observation_models import ParticleFilterTargetObservationModel
import numpy as np
import torch


OBS_DIM = 17
ROLLOUT_LEN = 20

def get_task_nums(plan, agent):
    active_anums = []
    i=0
    tasks = agent.encode_plan(plan)
    for a_num in range(len(plan.actions)):
        active_anums.append(tasks[a_num])
        i+=1
        if i > ROLLOUT_LEN - 1:
            break
    while i < ROLLOUT_LEN:
        active_anums.append(active_anums[-1])
        i+=1
    return active_anums

def build_hist_info(path):
    if len(path) > ROLLOUT_LEN - 1:
        path = path[:ROLLOUT_LEN - 1]

    mjc_obs_array = []
    if not path:
        mjc_obs_array = torch.tensor([[0.]*(2*OBS_DIM)] )
    else:
        mjc_obs_array = torch.tensor([[0.]*(OBS_DIM)] + [list(np.concatenate([s.get(utils.MJC_SENSOR_ENUM)[0,:]]))  for i, s in enumerate(path)] + [list(np.concatenate([s.get(utils.MJC_SENSOR_ENUM)[-1,:]]))  for i, s in enumerate(path[-1:])])
    mjc_obs_array = torch.flatten(mjc_obs_array)
    mjc_obs_array = [x.item() for x in list(mjc_obs_array)]
    
    return [len(path),
        np.array([0.]), 
        sum([1.0 if s.task[0] == 1 else 0.0 for s in path]),
        sum([1.0 if s.task[0] == 0 else 0.0 for s in path]),
        (path[-1].task)[0],
        [-1, -1.] + [s.task[0] for s in path],
        mjc_obs_array,
        path[-1].get_cont_out()[-1,:2]] if path \
    else [len(path), np.array([0.]), 0, 0, -1.0, [-1., -1.], mjc_obs_array, np.array([-1.,-1.])]

def build_aux_info(plan, conditioned_targ, a_num_idx):
    if a_num_idx <= len(conditioned_targ)-1:
        start_ts = plan.actions[a_num_idx].active_timesteps[0]
        angle = -plan.params['rob'].theta[:,start_ts][0]
        rot_mat = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        targ_pred = conditioned_targ[a_num_idx]
    else:
        start_ts = plan.actions[-1].active_timesteps[0]
        angle = -plan.params['rob'].theta[:,start_ts][0]
        rot_mat = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        targ_pred = plan.params['vantage'].value[:,0]
    # if len(conditioned_targ) > 0:
    #     targ_pred = conditioned_targ[0] ## repeat relative pose of target
    # else:
    
    # targ_pred = plan.params['targ'].value[:,0] - plan.params['rob'].pose[:,0] ## relative pose of target from the initial robot pose
    
    return targ_pred


def skolem_populate_fcn(plan, a_num_idx, repln=False):
    # vantage_points = np.array([np.array([2.5, 1.25]), np.array([2.5, 1.25]), np.array([3.75, 2.5]), np.array([3.75, 2.5]), np.array([2.5, 3.75]), np.array([2.5, 3.75]), np.array([1.25, 2.5]), np.array([1.25, 2.5])])
    # vantage_points_theta = np.array([np.array([-np.pi/4]), np.array([+np.pi/4]), np.array([np.pi/4]), np.array([3*np.pi/4]), np.array([3*np.pi/4]), np.array([5*np.pi/4]), np.array([5*np.pi/4]), np.array([7*np.pi/4])])
    
    ## initial check to see if there are many particles in the ray
    def is_in_ray(a_pose, target):
        ray_width = np.pi / 4  ## has 45-degree field of view on either side
        adjust_a_pose = (a_pose+np.pi/2)%(2*np.pi) -np.pi/2
        if target[0] > 0:
            return np.abs(np.arctan(target[1]/target[0]) - (adjust_a_pose)) <= ray_width
        else:
            return np.abs(np.arctan(target[1]/target[0]) - (adjust_a_pose - np.pi)) <= ray_width

    num_samples = plan.params['targ'].belief.samples.shape[0]
    num_particles_in_ray = 0
    for j in range(len(plan.params['targ'].belief.samples[:, :, -1])):
        if is_in_ray(plan.params['rob'].theta[:,plan.actions[a_num_idx].active_timesteps[0]], plan.params['targ'].belief.samples[j, :, plan.actions[a_num_idx].active_timesteps[0]] - plan.params['rob'].pose[:,plan.actions[a_num_idx].active_timesteps[0]]):
            num_particles_in_ray += 1
    if num_particles_in_ray >= .9 * num_samples:
        # assign the target to the mean of the particles in the ray -- means we have found the particle!
        plan.params['targ'].value[:, 0] = plan.params['targ'].belief.samples[:, :, plan.actions[a_num_idx].active_timesteps[0]].mean(axis=0)
        return ## do not advance to the next vantage point, nor overwrite the target

    def get_quadrant(pose):
        if pose[0] < 2.5 and pose[1] < 2.5:
            return 0
        elif pose[0] > 2.5 and pose[1] < 2.5:
            return 1
        elif pose[0] > 2.5 and pose[1] > 2.5:
            return 2
        else:
            return 3
        
    def get_num_beliefs_in_quadrant(beliefs, quadrant):
        if quadrant == 0:
            return np.sum(np.logical_and(beliefs[:, 0].numpy() < 2.5, beliefs[:, 1].numpy() < 2.5))
        elif quadrant == 1:
            return np.sum(np.logical_and(beliefs[:, 0].numpy() > 2.5, beliefs[:, 1].numpy() < 2.5))
        elif quadrant == 2:
            return np.sum(np.logical_and(beliefs[:, 0].numpy() > 2.5, beliefs[:, 1].numpy() > 2.5))
        else:
            return np.sum(np.logical_and(beliefs[:, 0].numpy() < 2.5, beliefs[:, 1].numpy() > 2.5))
        
    quadrant = get_quadrant(plan.params['rob'].pose[:,plan.actions[a_num_idx].active_timesteps[0]])
    num_beliefs_in_quadrant = get_num_beliefs_in_quadrant(plan.params['targ'].belief.samples[:,:,plan.actions[a_num_idx].active_timesteps[0]], quadrant)

    while num_beliefs_in_quadrant < 0.20 * num_samples:
        quadrant = (quadrant + 1) % 4
        num_beliefs_in_quadrant = get_num_beliefs_in_quadrant(plan.params['targ'].belief.samples[:,:,plan.actions[a_num_idx].active_timesteps[0]], quadrant)

    vantage_points = np.array([np.array([2., 2.]), np.array([3., 2.]), np.array([3., 3.]), np.array([2., 3.])])
    vantage_points_theta = np.array([np.array([5 * np.pi/4]), np.array([7*np.pi/4]), np.array([np.pi/4]), np.array([3*np.pi/4])])
    proposal_points = np.array([np.array([1.25, 1.25]), np.array([3.75, 1.25]), np.array([3.75, 3.75]), np.array([1.25, 3.75])])
    
    rob_angle = plan.params['rob'].theta[:,plan.actions[a_num_idx].active_timesteps[0]]
    theta_offset = rob_angle - (rob_angle % (2 * np.pi))

    # rand_noise = np.random.rand(2,) * 2. - 1

    plan.params['vantage'].value = np.concatenate([vantage_points[quadrant], vantage_points_theta[quadrant] - theta_offset]).reshape((3,1))
    plan.params['targ'].value[:, 0] = proposal_points[quadrant]



def refresh_config():
    config = {
        'observation_model': ParticleFilterTargetObservationModel,
        'skolem_populate_fcn': skolem_populate_fcn,
        'get_task_nums': get_task_nums,
        'build_hist_info': build_hist_info,
        'build_aux_info': build_aux_info,
        'agent_type': RnnGymFloorplanAgent,
        'gym_env_type': FloorplanEnvWrapper,
        'meta_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_meta_belief.json',
        'acts_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_acts_belief.json',
        'prob_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_prob_belief.json',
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