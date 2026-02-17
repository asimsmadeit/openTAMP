import importlib
from opentamp.core.internal_repr import parameter
from opentamp.core.internal_repr.domain import Domain
from opentamp.core.internal_repr.parameter_schema import ParameterSchema
from opentamp.core.internal_repr.predicate_schema import PredicateSchema
from opentamp.core.internal_repr.action_schema import ActionSchema
from opentamp.errors_exceptions import DomainConfigException, PredicateException, ImpossibleException
import re

class ParseDomainConfig(object):
    """
    Read the domain configuration data and spawn the corresponding Domain object (see Domain class).
    """
    @staticmethod
    def parse(meta_config, action_config):
        samplers_import_path = meta_config.get('samplers_import_path')
        d = Domain(ParseDomainConfig._create_param_schemas(meta_config),
                          ParseDomainConfig._create_pred_schemas(meta_config),
                          ParseDomainConfig._create_action_schemas(action_config),
                          samplers_import_path=samplers_import_path)

        return d

    @staticmethod
    def _create_param_schemas(meta_config):
        try:
            attr_imports = meta_config["attribute_imports"]
        except KeyError:
            attr_imports= {}
        
        attr_paths = {}
        for k in attr_imports:
            for v in attr_imports[k]:
                attr_paths[v] = importlib.import_module(k)

        super_types = {}
        param_schemas = {}
        for t in meta_config['types']:
            super_types[t] = [t]
            param_schemas[t] = {"_type" : eval("str"), "name" : eval("str")} # name added by default

        # Subtypes will inherit all attributes of their parent, but can override
        parent_types = {}
        if "subtypes" in meta_config:
            for parent, children in meta_config['subtypes']:
                for child in children:
                    parent_types[child] = parent
                    param_schemas[child] = {"_type" : eval("str"), "name" : eval("str")}

        for type in meta_config['type_attrs']:
            for k, v in meta_config['type_attrs'][type].items():
                param_schemas[type][k] = v
                if v in attr_paths:
                    if not hasattr(attr_paths[v], v):
                        raise DomainConfigException("%s not found in module %s!"%(v, attr_paths[v]))
                    param_schemas[type][k] = getattr(attr_paths[v], v)
                else:
                    try:
                        param_schemas[type][k] = eval(v)
                    except NameError as e:
                        raise DomainConfigException("Need to provide attribute import path for non-primitive %s."%v)

        # Second pass performs inheritance
        def inherit(cur_type, base_type):
            if cur_type not in parent_types: return
            parent = parent_types[cur_type]
            parent_attrs = param_schemas[parent]
            for key in parent_attrs:
                if key == 'pose' and 'value' in param_schemas[base_type]: continue
                if key == 'value' and 'pose' in param_schemas[base_type]: continue
                if key not in param_schemas[base_type]:
                    param_schemas[base_type][key] = param_schemas[parent][key]
            if base_type not in super_types:
                super_types[base_type] = [base_type]

            super_types[base_type].append(parent)
            inherit(parent, base_type)

        for t in param_schemas: inherit(t, t)

        for type_name, attr_dict in list(param_schemas.items()):
            assert "pose" in attr_dict or "value" in attr_dict
            obj_or_symbol = ParseDomainConfig._dispatch_obj_or_symbol(attr_dict)  # for now, beliefs are objects
            param_schemas[type_name] = ParameterSchema(type_name, getattr(parameter, obj_or_symbol), attr_dict, super_types[type_name])

        return param_schemas

    @staticmethod
    def _create_pred_schemas(meta_config):
        try:
            pred_path = importlib.import_module(meta_config["predicates_import_path"])
        except KeyError as e:
            raise e

        pred_schemas = {}
        
        for p_type, exp_types in meta_config["predicates"].items():
            if not hasattr(pred_path, p_type):
                raise PredicateException("Predicate type '%s' not defined!" % p_type)
            pred_schemas[p_type] = PredicateSchema(p_type, getattr(pred_path, p_type),
                                                   exp_types)

        return pred_schemas

    @staticmethod
    def _build_predicate_str(p_s):
        pred_strs = []
        count, prev_i = 0, 0
        for i, token in enumerate(p_s):
            if token == "(":
                count += 1
            if token == ")":
                count -= 1
                if count == 0:
                    next_str = p_s[prev_i:i+1].strip()
                    if next_str.find('(when') < 0:
                        pred_strs.append(p_s[prev_i:i+1].strip())
                    prev_i = i + 1
        return pred_strs

    @staticmethod
    def _create_action_schemas(action_config):
        action_schemas = {}
        for a_name, a_dict in list(action_config.items()):
            horizon = a_dict['horizon']
            
            # parse the predicates
            univ_params = {}
            excl_params = {}            
            predicates = []
            i = 0
            for precond in a_dict['pre']:
                precond_alt =  ParseDomainConfig._process_pred(precond, univ_params, excl_params, 'pre', i)
                predicates.append(precond_alt)
                i += 1
            
            for effect in a_dict['eff']:
                effect_alt = ParseDomainConfig._process_pred(effect, univ_params, excl_params, 'eff', i)
                predicates.append(effect_alt)
                i += 1
            
            non_deterministic = a_dict.get("non_deterministic", False)
            param_groups = a_dict.get('param_groups', [])

            action_schemas[a_name] = ActionSchema(a_name, horizon, a_dict['params'], param_groups, univ_params, predicates, excl_params, non_deterministic=non_deterministic)

        return action_schemas

    @staticmethod
    def _process_pred(pred, univ_params, excl_params, hl_info, idx):
        while 'forall' in pred:
            # universally quantified statement, create the new variable as universally quantified, enforce uniqueness, and give exceptions
            tmp_name = pred['forall'][0]
            while tmp_name in univ_params:
                tmp_name += '_' # add underscores to make names unique
            univ_params[tmp_name] = pred['forall'][1]
            if len(pred['forall']) > 2:
                excl_params[tmp_name] = pred['forall'][2:]
            else:
                excl_params[tmp_name] = {}
            pred = pred['pred']

        pred = ParseDomainConfig._parse_dict_pred(pred, hl_info, idx)
        return pred

    @staticmethod
    def _parse_dict_pred(pred, hl_info, idx):
        pred['hl_info'] = hl_info
        # ~ is a special character, denoting negation, in the "type" key
        pred['negated'] = (pred['type'][0] == '~')
        if pred['negated']:
            pred['type'] = pred['type'][1:] # remove ~ from type
        pred['active_timesteps'] = tuple(pred['active_timesteps']) 
        pred['store_active_timesteps'] = tuple(pred['active_timesteps']) # reference active timesteps
        pred['ind'] = idx
        return pred

    @staticmethod
    def _dispatch_obj_or_symbol(attr_dict):
        # decide whether this parameter is an Object or Symbol by looking at whether
        # it has an instance attribute named "pose" or one named "value" in the config file
        if "pose" in attr_dict:
            return "Object"
        elif "value" in attr_dict:
            return "Symbol"
        else:
            raise ImpossibleException("Can never reach here.")
