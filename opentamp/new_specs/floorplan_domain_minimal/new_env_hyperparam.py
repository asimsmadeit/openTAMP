import opentamp
from opentamp.policy_hooks.custom_agents.rnn_gym_floorplan_agent import RnnGymFloorplanAgent
from opentamp.envs.floorplan_env import FloorplanEnvWrapper

def refresh_config():
    config = {
        'agent_type': RnnGymFloorplanAgent,
        'gym_env_type': FloorplanEnvWrapper,
        'meta_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_meta.json',
        'acts_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_acts.json',
        'prob_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_prob.json',
    }

    return config