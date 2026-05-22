import os

# import pybullet as P
# PyBulletViewer imported locally in parse() when visual=True

from opentamp.core.internal_repr import problem, state
from opentamp.errors_exceptions import ProblemConfigException
from opentamp.core.util_classes.matrix import DimVector

import numpy as np

try:
    import tensorflow as tf
except:
    pass


class ParseProblemConfig(object):
    """
    Read the problem configuration data and spawn the corresponding initial Problem object (see Problem class).
    This is only done for spawning the very first Problem object, from the initial state specified in the problem configuration file.
    Validation is performed against the schemas stored in the Domain object self.domain.
    """

    @staticmethod
    def parse(
        problem_config,
        domain,
        env=None,
        openrave_bodies={},
        reuse_params=None,
        initial=None,
        visual=False,
        use_tf=False,
        sess=None,
    ):
        if env is None:
            try:
                # P.disconnect()
                pass
            except:
                pass

            if not visual:
                # env = P.connect(P.DIRECT)
                # P.resetSimulation()
                env = None
            else:
                from opentamp.core.util_classes.viewer import PyBulletViewer
                pbv = PyBulletViewer()
                pbv = pbv.create_viewer()
                env = pbv.env

        params = {}
        init_preds = set()
        invariant_set = set()
        
        if reuse_params is not None:
            params = reuse_params
        else:
            for obj_init in problem_config['init_objs']:
                obj_type = obj_init['type']
                obj_init['_type'] = obj_type
                del obj_init['type']
                obj_name = obj_init['name']
                try:
                    params[obj_name] = domain.param_schemas[obj_type].param_class(
                        attrs=obj_init,
                        attr_types=domain.param_schemas[obj_type].attr_dict,
                        class_types=domain.param_schemas[obj_type].types,
                    )
                    if obj_name in openrave_bodies:
                        params[obj_name].openrave_body = openrave_bodies[obj_name]
                        params[obj_name].geom = params[obj_name].openrave_body._geom
                except KeyError as e:
                    breakpoint()
                    raise ProblemConfigException(
                        "Parameter '%s' not defined in domain file." % obj_name
                    )
                except ValueError as e:
                    print(e)
                    raise ProblemConfigException(
                        "Some attribute type in parameter '%s' is incorrect." % obj_name
                    )

        for i, init_pred in enumerate(problem_config['init_preds']):
            p_objs = []
            for param_name in init_pred['args']:
                try:
                    p_objs.append(params[param_name])
                except KeyError:
                    raise ProblemConfigException(
                        "Parameter '%s' for predicate type '%s' not defined in domain file."
                        % (param_name, init_pred['type'])
                    )
            init_preds.add(
                domain.pred_schemas[init_pred['type']].pred_class(
                    name="initpred%d" % i,
                    params=p_objs,
                    expected_param_types=domain.pred_schemas[
                        init_pred['type']
                    ].expected_params,
                    env=env,
                )
            )
            
        if 'invariants' in problem_config:
            for i, invariant in enumerate(problem_config['invariants']):
                p_objs = []
                for param_name in invariant['args']:
                    try:
                        p_objs.append(params[param_name])
                    except KeyError:
                        raise ProblemConfigException(
                            "Parameter '%s' for predicate type '%s' not defined in domain file."
                            % (param_name, invariant['type'])
                        )
                
                invar_pred = domain.pred_schemas[invariant['name']].pred_class(
                        name="invariantpredpred%d" % i,
                        params=p_objs,
                        expected_param_types=domain.pred_schemas[
                            invariant['type']
                        ].expected_params,
                        env=env,
                    )
                
                invariant_set.add(invar_pred)
                init_pred.add(invar_pred)

        goal_preds = set()
        for i, goal_p in enumerate(problem_config['goals']):
            p_objs = []
            
            for param_name in goal_p['args']:
                try:
                    p_objs.append(params[param_name])
                except KeyError:
                    breakpoint()
                    raise ProblemConfigException(
                        "Parameter '%s' for predicate type '%s' not defined in domain file."
                        % (param_name, goal_p['type'])
                    )
            
            goal_preds.add(
                domain.pred_schemas[goal_p['type']].pred_class(
                    name="goalpred%d" % i,
                    params=p_objs,
                    expected_param_types=domain.pred_schemas[goal_p['type']].expected_params,
                    env=env,
                )
            )
        
        # use params and initial preds to create an initial State object
        initial_state = state.State(
            "initstate", params, init_preds, timestep=0, invariants=invariant_set
        )


        # use initial state to create Problem object
        initial_problem = problem.Problem(initial_state, goal_preds, env, sess=sess)
        return initial_problem
