class ActionSchema(object):
    """
    An action schema holds the following information.

    name: name of this action
    horizon: number of allotted timesteps
    params: ordered list of (name, type) of "true" parameters
    universally_quantified_params: mapping of {name: type} of dummy params used in forall expressions
    preds: list containing, for each predicate,
    - type of this predicate
    - arguments
    - negated (Boolean)
    - active_timesteps (tuple of (start_time, end_time))
    """
    def __init__(self, name, horizon, params, param_groups, universally_quantified_params, preds, exclude_params={}, non_deterministic=False):
        self.name = name
        self.horizon = horizon
        self.params = params
        self.param_groups = param_groups
        self.universally_quantified_params = universally_quantified_params
        self.exclude_params = exclude_params
        self.preds = preds
        self.non_deterministic = non_deterministic

        # Topologically sort self.param_groups so that each group comes after its prereqs
        if self.param_groups:
            name_to_group = {pg['group_name']: pg for pg in self.param_groups}
            visited = set()
            sorted_groups = []

            def visit(group):
                if group['group_name'] in visited:
                    return
                for prereq in group['prereqs']:
                    if prereq in name_to_group:
                        visit(name_to_group[prereq])
                visited.add(group['group_name'])
                if group['group_name'] not in sorted_groups:
                    sorted_groups.append(group)

            for pg in self.param_groups:
                visit(pg)
            self.param_groups = sorted_groups
