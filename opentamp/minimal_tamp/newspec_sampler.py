import numpy as np

def pose_sampler(plan, a_num, pln_ctx, param_group):
    ts = plan.actions[a_num].active_timesteps
    param_dict = {}
    for p in param_group.params:
        param_dict[p.name] = {}
        for attr in p.attrs:
            if attr == 'name' or attr == '_type':
                continue
            elif attr == 'speech':
                param_dict[p.name][attr] = np.array([[""]], dtype=object)
            elif attr == 'pose':
                param_dict[p.name][attr] = np.array([[1.0], [1.0]])
    
    return param_dict

def speech_sampler(plan, a_num, pln_ctx, param_group):
    ts = plan.actions[a_num].active_timesteps
    param_dict = {}
    for p in param_group.params:
        param_dict[p.name] = {}
        for attr in p.attrs:
            if attr == 'name' or attr == '_type':
                continue
            elif attr == 'speech':
                param_dict[p.name][attr] = np.array([["Hello World!"]], dtype=object)
            elif attr == 'pose':
                param_dict[p.name][attr] = np.array([[0.0], [0.0]])
    
    return param_dict