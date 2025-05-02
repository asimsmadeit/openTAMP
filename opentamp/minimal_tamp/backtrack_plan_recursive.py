from opentamp.core.parsing.parse_domain_config import ParseDomainConfig
from opentamp.core.parsing.parse_problem_config import ParseProblemConfig
from opentamp.pma.hl_solver import FDSolver
from opentamp.pma.hl_solver import HLState
from opentamp.core.internal_repr.problem import Problem
from opentamp.core.internal_repr.state import State
from opentamp.core.internal_repr.plan import Plan
import json
import heapq

class Node:
    def __init__(self, plan, abstract_state, env, custom_plan_logic, alpha = 0.0, beta = 0.0, epsilon = 1, start_act=0):
        self.plan = plan
        self.gen = refine_plan(plan, env, custom_plan_logic, start_act)
        self.abstract_state = abstract_state
        self.env = env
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
    def plan(self, ot_objs, prefix=None, label='temp_plan'):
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

def refine_plan(plan, env, custom_plan_logic, start_act=0):
    # note the yield calls, for termination
    while True:
        yield from refine_plan_helper(plan, env, custom_plan_logic, start_act)

def refine_plan_helper(plan, env, custom_plan_logic, start_act=0):
    """
    Recursively refines an abstract plan.
    
    Yields tuples of:
      (refined_text, fail_step, failure_info)
      
    - refined_text: The accumulated low-level refinement (e.g., partial text).
    - fail_step: The index in the plan where refinement failed. A value equal to len(plan)
                 indicates that all operators were successfully refined.
    - failure_info: A failure message or a PDDL fluent (e.g., "Unsatisfied(Introduction, missing thesis)")
                    produced by the low-level refinement.
                    
    Domain-specific functions gen_candidate_params and refine_op are used.
    """
    if start_act >= len(plan.actions):
        yield plan, 0, "successful refinement found", env 
        return

    # Generate candidate parameters using domain-specific code.
    cur_refinement, cur_failure_info = custom_plan_logic.refine_op(plan, env, start_act)
    if cur_refinement:
        # Recursively refine the rest of the plan.
        env = custom_plan_logic.env_step(env, plan, start_act)
        for plan, fail_step, failure_info, env in refine_plan_helper(plan, env, custom_plan_logic, start_act + 1):
            yield plan, fail_step + 1, failure_info, env
    else:
        # Yield each failure outcome immediately.
        yield plan, 0, cur_failure_info, env


def get_problem_from_abs_state(plan, prev_prob, abs_state, a_num):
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

def run_planner(ot_objs, env, custom_plan_logic, start_act=0, init_plan=None, label='temp_plan'):
    # TODO: replace string with list of predicate dicts, use HLState to parse abstract state
    planner = FDPlanner()
    assert init_plan is not None or start_act == 0 # need to specify initial plan for non-zero start_act
    if init_plan is None:
        plan = planner.plan(ot_objs, label=label)
    else:
        plan = planner.plan(ot_objs, label = label, prefix=init_plan.prefix(init_plan.actions[start_act].active_timesteps[1])) # TODO: how to do partial plan? use prefix? 
    root_node = Node(plan, [p for p in ot_objs.problem.init_state.preds], env, custom_plan_logic, epsilon=0.01, start_act=start_act)
    if plan is None:
        print('Plan unsolvable from initial state!')
        return None, env
    queue = []  # Priority queue
    heapq.heappush(queue, (root_node.heuristic, root_node))
    while queue:
        node = heapq.heappop(queue)[1]
        outcome = node.next_outcome()
        if outcome is None:
            continue
        plan, num_solved_acts, failure_info, new_env = outcome
        fail_step = num_solved_acts + node.start_act
        if fail_step == len(plan.actions):
            print('Plan solved!')
            return plan, new_env
        else:
            node.record_failure(fail_step, failure_info)
            heapq.heappush(queue, (node.heuristic, node))
            new_abstract_state = update_state_with_failure(failure_info)
            new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, fail_step)
            new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
            ot_objs.prob_str = new_prob_str
            ot_objs.problem = new_prob
            revised_plan = planner.plan(ot_objs, prefix=plan.prefix(plan.actions[fail_step].active_timesteps[1])) 
            if revised_plan is None:
                print('Task plan unsolvable from downstream state: ', new_abstract_state)
            else: # replan from failure point TODO add plan check for whether prefix + current abstract state is used
                plan_present = False
                for _, q_node in queue:
                    if plan_present_in_queue(q_node, revised_plan, new_abstract_state, fail_step):
                        plan_present = True
                        break
                if not plan_present:
                    print('Adding new node to queue from abstract state: ', new_abstract_state)
                    child_node = Node(revised_plan, new_abstract_state, new_env, custom_plan_logic, alpha=fail_step, beta=node.beta, start_act=fail_step)
                    heapq.heappush(queue, (child_node.heuristic, child_node))
    
    print('No plan found')
    return None, env

def mod_problem_with_env(problem_file, env_plan_attrs):
    for obj in problem_file['init_objs']:
        for attr, _ in obj.items():
            if (obj['name'], attr) in env_plan_attrs:
                obj[attr] = env_plan_attrs[(obj['name'], attr)]

def read_plan_from_files(meta_file_path, acts_file_path, problem_file_path, env):
    with open(meta_file_path, 'r') as f:
        meta_file = json.load(f)
    
    with open(acts_file_path, 'r') as f:
        acts_file = json.load(f)

    with open(problem_file_path, 'r') as f:
        problem_file = json.load(f)
    
    mod_problem_with_env(problem_file, env.plan_attrs)

    domain = ParseDomainConfig.parse(meta_file, acts_file)
    problem = ParseProblemConfig.parse(problem_file, domain)

    hl_solver = FDSolver(meta_file, acts_file)

    dom_str = hl_solver._translate_domain(meta_file, acts_file)
    prob_str = hl_solver.translate_problem(problem)

    ot_objs = OTObjs(dom_str, prob_str, domain, problem, hl_solver)

    return ot_objs

# TODO: pass in inital environment
def run_planner_from_files(meta_file_path, acts_file_path, problem_file_path, env):
    # TODO: add initialization logic using the abstract env file! 
    ot_objs = read_plan_from_files(meta_file_path, acts_file_path, problem_file_path, env)
    plan, new_env = run_planner(ot_objs, env)
    return plan