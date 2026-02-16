import numpy as np

def newspec_sampler(action, env, param_group):
    ts = action.active_timesteps
    param_dict = {}
    for p in action.params:
        param_dict[p.name] = {}
        for attr in p.attrs:
            if attr == 'name' or attr == '_type':
                continue
            elif attr == 'speech':
                param_dict[p.name][attr] = np.array([["Hello World!"]], dtype=object)
            elif attr == 'pose':
                param_dict[p.name][attr] = np.array([[1.0], [1.0]])
    
    return param_dict