# Minimal TAMP Framework

This directory contains a minimal implementation of a Task and Motion Planning (TAMP) framework. The system integrates symbolic planning with motion planning and learning-based components to solve complex robotic tasks.

## Overview

The minimal TAMP framework consists of several key components:

1. **Symbolic Planning**: Uses a Fast Downward (FD) planner to generate high-level action sequences
2. **Motion Planning**: Refines symbolic plans into executable trajectories
3. **Learning Components**: Neural networks that learn to predict actions and parameters
4. **Execution Monitoring**: Tracks plan execution and handles failures through replanning

## Main Components

### main.py

The entry point for the TAMP system. It orchestrates the planning, training, and rollout processes through several server classes:

- **PlanServer**: Generates plans and collects training data
- **TrainServer**: Trains neural network policies on collected data
- **RolloutServer**: Executes learned policies and evaluates performance

### Configuration

The system is configured through a config module (e.g., `grid_env_config.py`). Key elements include:

| Config Element | Description |
|----------------|-------------|
| `trial_name` | Name for the experiment run |
| `domain_file` | Path to the PDDL domain file metadata |
| `acts_file` | Path to the action definitions file |
| `problem_file` | Path to the PDDL problem file |
| `sim_cls` | Simulation environment class |
| `pln_ctx_cls` | Planning context class |
| `custom_plan_logic_cls` | Class for domain-specific planning logic |
| `custom_rollout_logic_cls` | Class for domain-specific execution logic |
| `model_dict` | Dictionary mapping policy names to neural network models |

### Environment Classes

The framework requires two environment classes that must implement specific APIs:

#### Simulation Environment (`sim_cls`)

The simulation environment is responsible for executing actions and providing observations. It must implement:

```python
class SimulationEnvironment:
    def reset(self):
        # Reset the environment to initial state
        # Returns: initial_observation, info
        
    def step(self, action):
        # Execute an action in the environment
        # Returns: observation, reward, done, truncated, info
        
    def render(self):
        # Render the current state
        # Returns: frame (image)
        
    def get_state(self):
        # Get the full state of the environment
        # Returns: state
        
    def is_success(self):
        # Check if the current state satisfies the goal
        # Returns: boolean
        
    def compute_stats_dict(self):
        # Compute statistics about the current episode
        # Returns: dictionary of statistics
```

#### Planning Context (`pln_ctx_cls`)

The planning context maintains the state for planning purposes and provides an interface between the symbolic planner and the physical environment:

```python
class PlanningContext:
    def __init__(self, x0, belief_dict=None, trajectory=None):
        # Initialize with initial state, belief distribution, and trajectory
        self.state = x0  # Current state
        self.belief_dict = belief_dict  # Belief distribution over states
        self.trajectory = trajectory  # History of states
        self.plan_attrs = {}  # Attributes for planning
        
    def get_state_inds(self):
        # Get indices for different state components
        # Returns: dictionary mapping parameter names to state indices
        
    def filter_belief_dict_from_obs(self, plan, t, obs):
        # Update belief distribution based on observation
        # Returns: updated belief dictionary
```

### Custom Logic Classes

The framework uses two main custom logic classes that must be implemented for each domain:

#### CustomPlanLogic

```python
class AbstractCustomPlanLogic:
    def refine_op(self, plan, env, a_num):
        # Refines a symbolic action into a motion plan
        # Returns (success, failure_info)
        
    def env_step(self, env, plan, a_num):
        # Updates the environment after executing an action
        # Returns updated environment
```

#### CustomRolloutLogic

```python
class AbstractCustomRolloutLogic:
    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        # Extracts a low-level action from the plan at time t
        
    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        # Extracts task parameters from the plan at time t
        
    def env_step_rollout(self, env, plan, a_num, new_samples):
        # Updates the environment during rollout
        
    def postproc_obs(self, obs, task_param):
        # Processes observations with task parameters
```

## Core Algorithms

### Backtracking Planner (backtrack_plan_recursive.py)

The `run_planner` function implements a backtracking search to find a valid plan. Here's a detailed walkthrough with code references:

1. **Initialization**:
   - Create an initial plan using the FD planner:
     ```python
     plan = planner.plan(ot_objs, label=label)
     ```
   - Create a root node with the initial plan and state:
     ```python
     root_node = Node(plan, [p for p in ot_objs.problem.init_state.preds], env, custom_plan_logic, epsilon=0.01, start_act=start_act)
     ```
   - Initialize a priority queue with the root node:
     ```python
     queue = []  # Priority queue
     heapq.heappush(queue, (root_node.heuristic, root_node))
     ```

2. **Search Loop**:
   - Pop the most promising node from the queue:
     ```python
     node = heapq.heappop(queue)[1]
     ```
   - Attempt to refine the node's plan by calling `next_outcome()`, which yields results from `refine_plan_helper`:
     ```python
     outcome = node.next_outcome()
     plan, num_solved_acts, failure_info, new_env = outcome
     ```
   - The refinement process in `refine_plan_helper` recursively tries to refine each action:
     ```python
     cur_refinement, cur_failure_info = custom_plan_logic.refine_op(plan, env, start_act)
     if cur_refinement:
         env = custom_plan_logic.env_step(env, plan, start_act)
         # Recursively refine the rest of the plan
     ```
   - If all actions are successfully refined (`fail_step == len(plan.actions)`), return the plan:
     ```python
     if fail_step == len(plan.actions):
         print('Plan solved!')
         return plan, new_env
     ```

3. **Handling Failures**:
   - If refinement fails, record the failure and update the node's heuristic:
     ```python
     node.record_failure(fail_step, failure_info)
     heapq.heappush(queue, (node.heuristic, node))
     ```
   - Update the abstract state with failure information:
     ```python
     new_abstract_state = update_state_with_failure(failure_info)
     ```
   - Create a new problem from the updated state:
     ```python
     new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, fail_step)
     ```
   - Generate a revised plan starting from the failure point:
     ```python
     revised_plan = planner.plan(ot_objs, prefix=plan.prefix(plan.actions[fail_step].active_timesteps[1]))
     ```
   - Check if a similar plan is already in the queue to avoid duplicates:
     ```python
     plan_present = False
     for _, q_node in queue:
         if plan_present_in_queue(q_node, revised_plan, new_abstract_state, fail_step):
             plan_present = True
             break
     ```
   - If the revised plan is new, add it to the queue:
     ```python
     if not plan_present:
         child_node = Node(revised_plan, new_abstract_state, new_env, custom_plan_logic, alpha=fail_step, beta=node.beta, start_act=fail_step)
         heapq.heappush(queue, (child_node.heuristic, child_node))
     ```

4. **Termination**:
   - Return a valid plan if found
   - Return None if the queue is exhausted without finding a valid plan:
     ```python
     print('No plan found')
     return None, env
     ```

The key insight of this algorithm is that it maintains a priority queue of partial plans, prioritizing those that have made the most progress (based on a heuristic that considers both the number of actions successfully refined and the number of failed attempts). When refinement fails, it updates the abstract state with failure information and generates a new plan from that point, effectively backtracking to explore alternative solutions.

### Plan Execution (rollout.py)

The `rollout_and_monitor_plan` function executes a plan and handles failures:

1. **Initial Planning**:
   - Generate an initial plan using the planner:
     ```python
     plan, final_env = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, label=label)
     ```

2. **Execution Loop**:
   - For each action in the plan:
     - Check if action preconditions are satisfied:
       ```python
       if len(act.get_failed_preds(priority=4)) > 0:
           print('Rollout failure at action: ', act.name, 'with preds: ', act.get_failed_preds(priority=4))
           break
       ```
     - Collect samples for learning:
       ```python
       samples['hl'].extend([(init_obs, act_lst_idx) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
       samples['hl_param'].extend([(init_obs, custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, act.active_timesteps[0])) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
       ```
     - Execute the action and collect more samples:
       ```python
       init_obs = rollout_action(plan, env, custom_rollout_logic, act_idx, init_obs, samples['hl_param'][-1][1], samples[act.name], frames)
       ```
     - Update the environment state:
       ```python
       env.pln_ctx = custom_rollout_logic.env_step_rollout(env.pln_ctx, plan, act_idx, samples)
       ```
   - If all actions execute successfully, return the plan and samples:
     ```python
     if plan_success:
         print('Execution monitoring rolled out successfully!')
         return plan, env, samples, frames
     ```

3. **Replanning**:
   - If execution fails, gather failure information:
     ```python
     fail_info = gather_failure_state_at_anum(plan, act_idx)
     ```
   - Update the abstract state with failure information:
     ```python
     new_abstract_state = update_state_with_failure(fail_info)
     ```
   - Create a new problem from the updated state:
     ```python
     new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
     ```
   - Generate a revised plan starting from the failure point:
     ```python
     plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, init_plan=plan, label=label)
     ```
   - Continue execution with the revised plan

## Usage

To run the TAMP system:

```bash
python -m opentamp.minimal_tamp.main --config opentamp.minimal_tamp.configs.grid_env_config
```

For planning only (no training or rollouts):

```bash
python -m opentamp.minimal_tamp.main --config opentamp.minimal_tamp.configs.grid_env_config --plan_only
```

## Utilities

The repository includes several utility scripts:

- **plot_losses.py**: Visualizes training losses
- **load_pkl.py**: Loads and inspects pickle files

## Execution Flow

1. **Planning Phase**: Collect data through planning (PlanServer)
2. **Training Phase**: Train policies on collected data (TrainServer)
3. **Rollout Phase**: Execute learned policies (RolloutServer)

Each phase runs for a configurable amount of time, with data collection continuing throughout all phases.

## Metrics & Logging (🚧 Under Construction 🚧)

This section describes how to access and interpret experiment metrics, loss curves, and custom environment statistics.

### a. Loss Curves

- **Where to find:**  
  Loss curves for each policy are saved as `.pkl` files in the `weights/` subdirectory of your trial directory (e.g., `experiment_logs/server_sample_grid_0/weights/hl_training_losses.pkl`).

- **How to plot:**  
  Use the provided plotting script:
  ```bash
  python -m opentamp.minimal_tamp.plot_losses server_sample_grid_0
  ```
  This will display and/or save plots of the training loss curves for each policy.

### b. Custom Metrics from the Environment

- **Where to find:**  
  Custom metrics (such as success rates, rewards, or episode statistics) are typically saved in the `stats/` subdirectory of your trial directory, e.g., `experiment_logs/server_sample_grid_0/stats/rollout_stats_server0_0.json`.

- **How to read:**  
  These files are in JSON format and can be loaded with any standard JSON tool or Python's `json` module. You can also use `load_pkl.py` for `.pkl` files.

- **What do the numbers mean?**  
  The meaning of each metric depends on your environment's `compute_stats_dict()` method. Typical fields include:
    - `success`: Whether the episode was successful
    - `num_steps`: Number of steps taken
    - (TODO: Add more fields and their meanings as your environment evolves)

### c. TODOs / Under Progress

> **🚧 TODO: Expand this section! 🚧**
>
> - Add more details and examples for analyzing custom metrics.
> - Document any additional logging or monitoring tools.
> - Provide example scripts for summarizing or visualizing rollout statistics.
> - Link to any dashboards or external logging (e.g., wandb) if used.
>
> _Please update this section as new metrics and logging features are added!_

