from opentamp.minimal_tamp.tmp_domain_method import refine_op
from opentamp.core.parsing.parse_domain_config import ParseDomainConfig
from opentamp.core.parsing.parse_problem_config import ParseProblemConfig
from opentamp.pma.hl_solver import FDSolver
from opentamp.pma.custom_solvers.toy_solver import ToySolver
from opentamp.pma.hl_solver import HLState
from opentamp.core.internal_repr.problem import Problem
from opentamp.core.internal_repr.state import State
import json
import heapq
import argparse

class Node:
    def __init__(self, plan, abstract_state, heuristic = 0,start_act=0):
        self.plan = plan
        self.gen = refine_plan(plan, start_act)
        self.abstract_state = abstract_state
        self.heuristic = 0
        self.start_act = start_act
    def next_outcome(self):
        return next(self.gen, None)
    
    def record_failure(self, fail_step, fail_info):
        self.gen = refine_plan(self.plan, 0) # TODO do a num_solve_attempts thing before you pop, for now tries infinite resolves

    def update_state_with_failure(self, fail_info):
        fail_info.sort(key=lambda x: x['active_timesteps'][0])

        # do this to remove duplicates / process negation
        fail_info_parse = []
        hl_state = HLState(fail_info_parse)
        for pred in fail_info:
            hl_state.add_pred_from_dict(pred)

        return hl_state.get_preds()
    
    def __lt__(self, other):
        return self.heuristic <= other.heuristic # handle ties arbitrarily (equal priority nodes can be popped in any order)


class FDPlanner:
    def plan(self, ot_objs, prefix=None):
        plan_str = ot_objs.hl_solver.run_planner(ot_objs.prob_str, ot_objs.dom_str, prefix=prefix, label='temp_plan')
        plan = ot_objs.hl_solver.get_plan(plan_str, ot_objs.domain, ot_objs.problem)

        return plan
    
class OTObjs:
    def __init__(self, dom_str, prob_str, domain, problem, hl_solver):
        self.dom_str = dom_str
        self.prob_str = prob_str
        self.domain = domain
        self.problem = problem
        self.hl_solver = hl_solver


def refine_plan(plan, start_act=0):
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
        yield plan, 0, "successful refinement found"
        return

    # Generate candidate parameters using domain-specific code.
    cur_refinement, cur_failure_info = refine_op(plan, start_act)
    if cur_refinement:
        # Recursively refine the rest of the plan.
        for plan, fail_step, failure_info in refine_plan(plan, start_act + 1):
            yield plan, fail_step + 1, failure_info
    else:
        # Yield each failure outcome immediately.
        yield plan, 0, cur_failure_info




def get_problem_from_abs_state(plan, prev_prob, abs_state, a_num):
    new_state = State("tmp", plan.params.copy(), abs_state, a_num, [])
    goal_preds = prev_prob.goal_preds.copy()
    new_problem = Problem(new_state, goal_preds, prev_prob.env, False, start_action=a_num)

    return new_problem

def run_planner(ot_objs, start_act=0):
    # TODO: replace string with list of predicate dicts, use HLState to parse abstract state
    planner = FDPlanner()
    plan = planner.plan(ot_objs)
    root_node = Node(plan, [p for p in ot_objs.problem.init_state.preds], start_act=start_act)
    queue = []  # Priority queue
    heapq.heappush(queue, (root_node.heuristic, root_node))
    while queue:
        node = heapq.heappop(queue)[1]
        outcome = node.next_outcome()
        if outcome is None:
            continue
        plan, num_solved_acts, failure_info = outcome
        fail_step = num_solved_acts + node.start_act
        if fail_step == len(plan.actions):
            print('Plan solved!')
            breakpoint()
            return plan
        else:
            node.record_failure(fail_step, failure_info)
            heapq.heappush(queue, (0, node))
            new_abstract_state = node.update_state_with_failure(failure_info)
            new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, fail_step)
            new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
            ot_objs.prob_str = new_prob_str
            ot_objs.problem = new_prob
            revised_plan = planner.plan(ot_objs, prefix=plan.prefix(plan.actions[fail_step].active_timesteps[1])) # how to do partial plan? use plan prefix method...
            if revised_plan is not None:
                child_node = Node(revised_plan, new_abstract_state, start_act=fail_step)
                heapq.heappush(queue, (1, child_node))
    
    print('No plan found')

def read_plan_from_files(meta_file_path, acts_file_path, problem_file_path):
    with open(meta_file_path, 'r') as f:
        meta_file = json.load(f)
    
    with open(acts_file_path, 'r') as f:
        acts_file = json.load(f)

    with open(problem_file_path, 'r') as f:
        problem_file = json.load(f)

    domain = ParseDomainConfig.parse(meta_file, acts_file)
    problem = ParseProblemConfig.parse(problem_file, domain)

    hl_solver = FDSolver(meta_file, acts_file)

    dom_str = hl_solver._translate_domain(meta_file, acts_file)
    prob_str = hl_solver.translate_problem(problem)

    ot_objs = OTObjs(dom_str, prob_str, domain, problem, hl_solver)

    return ot_objs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run the planner with specified domain and problem files')
    parser.add_argument('--meta_file_path', default='minimal_tamp/sample_domain/sample_meta.json',
                        help='Path to the meta file')
    parser.add_argument('--acts_file_path', default='minimal_tamp/sample_domain/sample_acts.json',
                        help='Path to the acts file')
    parser.add_argument('--prob_file_path', default='minimal_tamp/sample_domain/sample_prob.json',
                        help='Path to the problem file')
    
    args = parser.parse_args()
    
    meta_file_path = args.meta_file_path
    acts_file_path = args.acts_file_path
    problem_file_path = args.prob_file_path
    ot_objs = read_plan_from_files(meta_file_path, acts_file_path, problem_file_path)
    run_planner(ot_objs)