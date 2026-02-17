import importlib


class ParameterGroup(object):
    """
    A parameter group is a collection of parameters that are used together in an action.
    """
    def __init__(self, name, parameters, sampler, prereqs, samplers_import_path=None):
        """
        Args:
            name: Name of this parameter group
            parameters: List of Parameter objects (grounded)
            sampler: Either a callable (action, env, param_group) -> param_dict,
                    or a string name of the sampler to import from samplers_import_path
            prereqs: List of ParameterGroup objects that must be sampled before this group
            samplers_import_path: Module path (e.g. 'opentamp.minimal_tamp.newspec_sampler')
                    used to resolve sampler string to callable. Required when sampler is a string.
        """
        self.name = name
        self.params = parameters
        self.prereqs = prereqs

        if callable(sampler):
            self.sampler = sampler
        elif isinstance(sampler, str) and samplers_import_path:
            samplers_module = importlib.import_module(samplers_import_path)
            self.sampler = getattr(samplers_module, sampler)
        else:
            raise ValueError("sampler must be a callable or a string with samplers_import_path provided")