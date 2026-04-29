from opentamp.core.parsing.parse_domain_config import ParseDomainConfig
from opentamp.core.parsing.parse_problem_config import ParseProblemConfig
from opentamp.pma.hl_solver import FDSolver
from opentamp.pma.hl_solver import HLState
from opentamp.core.internal_repr.problem import Problem
from opentamp.core.internal_repr.state import State
from opentamp.core.internal_repr.plan import Plan
from opentamp.core.util_classes.matrix import Vector
import json
import heapq
import copy
import numpy as np
## TODO TEMPORARY IMPORT FOR MOCKING, DEBUG LATER WHEN MOD SPEC
# from opentamp.minimal_tamp.newspec_sampler import newspec_sampler
from opentamp.minimal_tamp.belief_domain_logic_pop import logic_pop_belief_domain
from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum

DEBUG = False
MAX_SAMPLES_SINGLE_ACTION = 2
MAX_SAMPLES_BEFORE_BACKTRACK = 2
MAX_REPLAN_ATTEMPTS = 5

class Node:
    def __init__(self, plan, abstract_state, pln_ctx, custom_plan_logic, alpha = 0.0, beta = 0.0, epsilon = 1, start_act=0):
        self.plan = plan
        self.gen = refine_plan(plan, pln_ctx, custom_plan_logic, start_act)
        self.abstract_state = abstract_state
        self.pln_ctx = pln_ctx
        self.custom_plan_logic = custom_plan_logic
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.heuristic_update() # beta distribution on successes / failures as heuristic
        self.start_act = start_act
    
    def heuristic_update(self):
        self.heuristic = self.beta - self.alpha * self.epsilon

    def next_outcome(self):
        return next(self.gen, None)
    
    def record_failure(self, fail_step, fail_info):
        # Record failure info, update alpha to the current progress in plan, and increase failures by 1
        self.beta += 1
        self.heuristic_update()

    def __lt__(self, other):
        return self.heuristic <= other.heuristic # handle ties arbitrarily (equal priority nodes can be popped in any order)


class FDPlanner:
    def plan(self, ot_objs, prefix=None, label='temp_plan', plan_lock=None):
        if plan_lock is not None:
            with plan_lock:
                plan_str = ot_objs.hl_solver.run_planner(ot_objs.prob_str, ot_objs.dom_str, prefix=prefix, label=label)
        else:
            plan_str = ot_objs.hl_solver.run_planner(ot_objs.prob_str, ot_objs.dom_str, prefix=prefix, label=label)
        
        if plan_str == Plan.IMPOSSIBLE:
            return None

        plan = ot_objs.hl_solver.get_plan(plan_str, ot_objs.domain, ot_objs.problem)

        return plan
    
class OTObjs:
    def __init__(self, dom_str, prob_str, domain, problem, hl_solver):
        self.dom_str = dom_str
        self.prob_str = prob_str
        self.domain = domain
        self.problem = problem
        self.hl_solver = hl_solver


def update_state_with_failure(fail_info):
    """
    Updates the abstract state with failure information.
    
    This function processes the failure information and creates
    a new abstract state that incorporates the failure constraints.
    
    Args:
        fail_info: List of failure predicates
        
    Returns:
        The updated abstract state as a list of predicates
    """
    fail_info.sort(key=lambda x: x['active_timesteps'][0])

    # do this to remove duplicates / process negation
    fail_info_parse = []
    hl_state = HLState(fail_info_parse)
    for pred in fail_info:
        hl_state.add_pred_from_dict(pred)

    return hl_state.get_preds()

def same_abstract_state(state1, state2):
    for pred in state1:
        if pred.get_rep() not in [p.get_rep() for p in state2]:
            return False
    for pred in state2:
        if pred.get_rep() not in [p.get_rep() for p in state1]:
            return False
    return True

def refine_plan(plan, pln_ctx, custom_plan_logic, start_act=0):
    # note the yield calls, for termination
    while True:
        yield from refine_plan_helper(plan, pln_ctx, custom_plan_logic, start_act)

def fill_param_with_sample(p, sample, timesteps):
    for attr in p.attrs:
        if attr == 'name' or attr == '_type':
            continue
        attr_type = p.get_attr_type(attr)
        if not p.is_symbol() and issubclass(attr_type, Vector):
            arr = getattr(p,attr)
            arr[:, timesteps[0]+1:timesteps[1]+1] = sample[p.name][attr]
        else:
            setattr(p,attr, sample[p.name][attr])

class MockGroup:
    def __init__(self, params):
        self.params = params
        self.sample_args = None

def refine_single_action(plan, pln_ctx, a_num, custom_plan_logic):
    num_samples = 0
    num_samples_for_act = 0
    group_idx = 0
    failed_preds = ""
    action = plan.actions[a_num]
    groups = action.param_groups

    while num_samples < MAX_SAMPLES_SINGLE_ACTION:
        if group_idx >= len(groups):
            break

        group = action.param_groups[group_idx]
        
        # deepcopy the action to avoid modifying the original action object
        sample = group.sampler(copy.deepcopy(plan), a_num, copy.deepcopy(pln_ctx), copy.deepcopy(group))

        num_samples += 1
        num_samples_for_act += 1

        success_sample = False
        if sample is None:
            success_sample = False
        else:
            for p in group.params:
                fill_param_with_sample(p, sample, [action.active_timesteps[0], action.active_timesteps[1]])

            # ensure current context is loaded for env objects
            for pred in action.preds:
                pred['pred'].env = pln_ctx

            failed_preds = action.get_failed_preds(priority=4, exclude_params=[p for later_group in groups[group_idx+1:] for p in later_group.params] + [p for p in group.params])

            success_sample = len(failed_preds) == 0

        if success_sample:
            # successful refinement for this parameter group found, move to next parameter group
            group_idx += 1
            num_samples_for_act = 0
        else:
            # if failed to sample, and have tried this parameter group too many times, backtrack to prior parameter group
            if num_samples_for_act >= MAX_SAMPLES_BEFORE_BACKTRACK:
                # backtrack to prior parameter group, backtrack and resample
                group_idx = max(0, group_idx - 1)
                num_samples_for_act = 0

    if group_idx >= len(groups):
        return True, "successful refinement found"
    else:
        fail_info = gather_failure_state_at_anum(plan, a_num)
        fail_info = custom_plan_logic.modify_preds_from_failure(fail_info, pln_ctx, plan, a_num)
        return False, fail_info # return last sampled pred failure

def refine_plan_helper(plan, pln_ctx, custom_plan_logic, start_act=0):
    """
    Recursively refines an abstract plan.
    
    This function attempts to refine each action in the plan sequentially.
    If an action refinement fails, it yields the failure information.
    If all actions are successfully refined, it yields the complete plan.
    
    Args:
        plan: The Plan object to refine
        pln_ctx: The planning context environment
        custom_plan_logic: Domain-specific planning logic
        start_act: Index of the first action to refine (default: 0)
        
    Yields:
        tuple: (plan, fail_step, failure_info, pln_ctx)
            - plan: The current plan
            - fail_step: The index where refinement failed (or 0 if successful)
            - failure_info: Information about the failure
            - pln_ctx: The updated planning context environment
    """
    if start_act >= len(plan.actions):
        yield plan, 0, "successful refinement found", pln_ctx 
        return

    # Generate candidate parameters using domain-specific code.
    cur_refinement, cur_failure_info = refine_single_action(plan, pln_ctx, start_act, custom_plan_logic)
    if cur_refinement:
        # Recursively refine the rest of the plan.
        pln_ctx = custom_plan_logic.env_step(copy.deepcopy(pln_ctx), plan, start_act)
        for plan, fail_step, failure_info, pln_ctx in refine_plan_helper(plan, pln_ctx, custom_plan_logic, start_act + 1):
            yield plan, fail_step + 1, failure_info, pln_ctx
    else:
        # Yield each failure outcome immediately.
        yield plan, 0, cur_failure_info, pln_ctx


def update_ot_objs_from_execution_failure(ot_objs, plan, act_idx, fail_info=None):
    """
    Updates ot_objs with a new problem derived from execution failure at act_idx.
    Modifies ot_objs.prob_str and ot_objs.problem in place.

    Args:
        ot_objs: OpenTAMP objects (domain, problem, hl_solver)
        plan: The current plan
        act_idx: Index of the action where execution failed
        fail_info: Optional pre-computed failure info (e.g. from modify_preds_from_failure).
                   When provided, used to build the new problem's init state. If None, gathered
                   via gather_failure_state_at_anum.

    Returns:
        new_abstract_state: The updated abstract state (list of preds for new planner)
    """
    if fail_info is None:
        fail_info = gather_failure_state_at_anum(plan, act_idx)
    new_abstract_state = update_state_with_failure(fail_info)
    new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
    new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
    ot_objs.prob_str = new_prob_str
    ot_objs.problem = new_prob
    return new_abstract_state


def get_problem_from_abs_state(plan, prev_prob, abs_state, a_num):
    """
    Creates a new problem from an updated abstract state.
    
    This function creates a new planning problem that starts from
    the given abstract state and preserves the original goal.
    
    Args:
        plan: The current plan
        prev_prob: The previous problem
        abs_state: The updated abstract state
        a_num: The action index where replanning starts
        
    Returns:
        The new Problem object
    """
    new_state = State("tmp", plan.params.copy(), abs_state, a_num, [])
    goal_preds = prev_prob.goal_preds.copy()
    new_problem = Problem(new_state, goal_preds, prev_prob.env, False, start_action=a_num)

    return new_problem

def plan_present_in_queue(node, revised_plan, new_abstract_state, fail_step):
    # check action prefix + abstract state in current point
    if node.start_act != fail_step:
        return False
    for i in range(fail_step):
        if node.plan.actions[i].name != revised_plan.actions[i].name:
            return False
    return same_abstract_state(node.abstract_state, new_abstract_state)

def run_planner(ot_objs, pln_ctx, custom_plan_logic, start_act=0, init_plan=None, label='temp_plan', plan_lock=None):
    """
    Implements a backtracking search to find a valid plan.
    
    This function uses a priority queue to explore different plan refinements,
    prioritizing plans that have made the most progress. When refinement fails,
    it updates the abstract state with failure information and generates new plans.
    
    Args:
        ot_objs: OpenTAMP objects containing domain, problem, and solver
        pln_ctx: The planning context environment
        custom_plan_logic: Domain-specific planning logic
        start_act: Index of the first action to refine (default: 0)
        init_plan: Initial plan to refine (required if start_act > 0)
        label: Label for the plan (default: 'temp_plan')
        
    Returns:
        tuple: (plan, pln_ctx)
            - plan: The refined plan if successful, None otherwise
            - pln_ctx: The updated planning context environment
    """
    planner = FDPlanner()
    assert init_plan is not None or start_act == 0 # need to specify initial plan for non-zero start_act
    if init_plan is None:
        plan = planner.plan(ot_objs, label=label, plan_lock=plan_lock)
    else:
        plan = planner.plan(ot_objs, label = label, prefix=init_plan.prefix(init_plan.actions[start_act].active_timesteps[1]), plan_lock=plan_lock)
    root_node = Node(plan, [p for p in ot_objs.problem.init_state.preds], pln_ctx, custom_plan_logic, epsilon=0.01, start_act=start_act)
    if plan is None:
        print('Plan unsolvable from initial state!')
        return None, pln_ctx
    queue = []  # Priority queue
    heapq.heappush(queue, (root_node.heuristic, root_node))
    num_refine_steps = 0
    while queue and num_refine_steps < MAX_REPLAN_ATTEMPTS:
        node = heapq.heappop(queue)[1]
        outcome = node.next_outcome()
        if outcome is None:
            continue
        plan, num_solved_acts, failure_info, pln_ctx = outcome
        fail_step = num_solved_acts + node.start_act
        if fail_step == len(plan.actions):
            if DEBUG:
                print('Plan solved!')
            return plan, pln_ctx
        else:
            if DEBUG:
                print('Failed to refine action!')
            node.record_failure(fail_step, failure_info)
            heapq.heappush(queue, (node.heuristic, node))
            new_abstract_state = update_state_with_failure(failure_info)
            new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, fail_step)
            new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
            ot_objs.prob_str = new_prob_str
            ot_objs.problem = new_prob
            revised_plan = planner.plan(ot_objs, prefix=plan.prefix(plan.actions[fail_step].active_timesteps[1]), plan_lock=plan_lock) 
            if revised_plan is None:
                print('Task plan unsolvable from downstream state: ', new_abstract_state)
            else: # replan from failure point TODO add plan check for whether prefix + current abstract state is used
                plan_present = False
                for _, q_node in queue:
                    if plan_present_in_queue(q_node, revised_plan, new_abstract_state, fail_step):
                        plan_present = True
                        break
                if not plan_present:
                    if DEBUG:
                        print('Adding new node to queue from abstract state: ', new_abstract_state)
                    child_node = Node(revised_plan, new_abstract_state, pln_ctx, custom_plan_logic, alpha=fail_step, beta=node.beta, start_act=fail_step)
                    heapq.heappush(queue, (child_node.heuristic, child_node))
        num_refine_steps += 1
    print('No plan found')
    if DEBUG:
        breakpoint()
    return None, pln_ctx

def read_plan_from_files(meta_file_path, acts_file_path, problem_file_path, custom_plan_logic, pln_ctx):
    """
    Reads planning files and creates OpenTAMP objects for planning.
    
    This function:
    1. Loads domain metadata, action definitions, and problem files
    2. Modifies the problem with environment-specific attributes
    3. Parses domain and problem configurations
    4. Creates a high-level solver
    5. Translates domain and problem to solver format
    
    Args:
        meta_file_path: Path to the domain metadata file
        acts_file_path: Path to the action definitions file
        problem_file_path: Path to the problem file
        env: The planning context environment
        
    Returns:
        OTObjs: Container with domain, problem, and solver objects
    """
    with open(meta_file_path, 'r') as f:
        meta_file = json.load(f)
    
    with open(acts_file_path, 'r') as f:
        acts_file = json.load(f)

    with open(problem_file_path, 'r') as f:
        problem_file = json.load(f)

    custom_plan_logic.populate_problem_file(problem_file, pln_ctx)  ## this applies the planning_context attributes to the problem file, for the solver

    domain = ParseDomainConfig.parse(meta_file, acts_file)
    problem = ParseProblemConfig.parse(problem_file, domain)

    hl_solver = FDSolver(meta_file, acts_file)

    dom_str = hl_solver._translate_domain(meta_file, acts_file)
    prob_str = hl_solver.translate_problem(problem)

    ot_objs = OTObjs(dom_str, prob_str, domain, problem, hl_solver)

    return ot_objs

# def run_planner_from_files(meta_file_path, acts_file_path, problem_file_path, custom_plan_logic, pln_ctx):
#     """
#     Runs the planner using domain, action, and problem files.
    
#     This function:
#     1. Reads planning files to create OpenTAMP objects
#     2. Runs the planner with these objects and the environment
    
#     Args:
#         meta_file_path: Path to the domain metadata file
#         acts_file_path: Path to the action definitions file
#         problem_file_path: Path to the problem file
#         env: The planning context environment
        
#     Returns:
#         Plan: The generated plan if successful, None otherwise
#     """
#     # TODO: add initialization logic using the abstract env file! 
#     ot_objs = read_plan_from_files(meta_file_path, acts_file_path, problem_file_path, custom_plan_logic, pln_ctx)
#     plan, pln_ctx = run_planner(ot_objs, pln_ctx)
#     return plan