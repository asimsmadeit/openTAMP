from collections import OrderedDict
from opentamp.core.util_classes.openrave_body import OpenRAVEBody
import opentamp.policy_hooks.utils.policy_solver_utils as utils
from opentamp.policy_hooks.utils.policy_solver_utils import *
from opentamp.policy_hooks.utils.load_task_definitions import get_tasks, plan_from_str

mapping_file = 'policy_hooks/mjc_spot_mapping'

def get_vector(config):
    # construct state_include, action_include, target_include vectors
    concr_gym_env = config['gym_env_type']()
    return concr_gym_env.get_vector()


def get_random_initial_state_vec(config, plans, dX, state_inds, conditions):
    # empty targ maps, just pass the observation itself
    concr_gym_env = config['gym_env_type']()
    return [concr_gym_env.get_random_init_state()], []


def get_plans(use_tf=False, params=None):
    # do vacuously for now

    openrave_bodies = {}

    # TODO FIX THE OPENRAVE WEIRDNESS
    if params:
        for param in list(params.values()):
            if hasattr(param, 'geom'):
                if not hasattr(param, 'openrave_body') or param.openrave_body is None:
                    param.openrave_body = OpenRAVEBody(0, param.name, param.geom)
                openrave_bodies[param.name] = param.openrave_body

    return {}, openrave_bodies, None
