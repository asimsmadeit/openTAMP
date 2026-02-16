from __future__ import annotations
import numpy as np
from typing import List

# GridActionAdapter: continuous delta -> sequence of primitives
class GridActionAdapter:
    """
    Converts desired 2D delta (dx, dz) into Rotate± / MoveAhead primitives
    and applies them on the environment.
    """
    def __init__(self, grid_step_m: float, rot_step_deg: float, max_forward_per_tick: int = 40):
        self.grid = float(grid_step_m)
        self.rot = float(rot_step_deg)
        self.max_forward = int(max_forward_per_tick)
        self.frames_callback = None

    @staticmethod
    def _wrap_deg(a: float) -> float:
        a = (a + 180.0) % 360.0 - 180.0
        return a

    def _rot_prims_to_face(self, yaw_deg: float, target_deg: float) -> List[str]:
        """Rotate to face target heading (snapped to cardinal)."""
        err = self._wrap_deg(target_deg - yaw_deg)
        n = int(round(err / self.rot))
        
        if n == 0:
            return []
        prim = "RotateRight" if n > 0 else "RotateLeft"
        return [prim] * abs(n)

    def _forward_count(self, dist: float) -> int:
        # Avoid overshooting - use floor instead of round
        return int(min(self.max_forward, np.floor(dist / self.grid)))

    def apply_delta(self, env, dx_dz: np.ndarray):
        dx, dz = float(dx_dz[0]), float(dx_dz[1])
        
        if abs(dx) < 1e-9 and abs(dz) < 1e-9:
            obs = env.render_observation() if hasattr(env, "render_observation") else None
            return obs, 0.0, False, False, {"primitives": []}, []

        # Current pose
        x, z, yaw_rad = env.get_robot_pose()
        yaw_deg = float(np.rad2deg(yaw_rad))

        # Desired heading
        desired_deg = float(np.rad2deg(np.arctan2(dx, dz)))
        
        # Snap to nearest cardinal (prevents oscillation)
        target_deg = round(desired_deg / self.rot) * self.rot
        target_deg = self._wrap_deg(target_deg)
        
        turn_prims = self._rot_prims_to_face(yaw_deg, target_deg)

        dist = float(np.hypot(dx, dz))
        fwd_count = self._forward_count(dist)
        
        if fwd_count <= 0 or dist < 1e-3:
            obs = env.render_observation() if hasattr(env, "render_observation") else None
            return obs, 0.0, False, False, {"primitives": []}, []

        # Execute primitives
        prim_log: List[str] = []
        last = (None, 0.0, False, False, {})

        # Rotation phase
        for p in turn_prims:
            last = env.step_primitive(p)
            prim_log.append(p)
            if self.frames_callback:
                self.frames_callback(env)
            if last[2] or last[3]:  # done or truncated
                obs, rew, done, trunc, info = last
                info = dict(info or {})
                info["primitives"] = prim_log
                return obs, rew, done, trunc, info, prim_log

        # Forward movement phase
        steps_made = 0
        max_tries = fwd_count * 4
        tries = 0
        
        while steps_made < fwd_count and tries < max_tries:
            tries += 1
            last = env.step_primitive("MoveAhead")
            prim_log.append("MoveAhead")
            if self.frames_callback:
                self.frames_callback(env)

            action_succeeded = last[4].get("action_succeeded", True) if isinstance(last[4], dict) else True
            
            if not action_succeeded:
                # Collision - stop immediately
                print(f"[GridAdapter] Collision at step {steps_made}/{fwd_count}. Stopping.")
                obs, rew, done, trunc, info = last
                info = dict(info or {})
                info["primitives"] = prim_log
                info["action_success"] = False
                return obs, rew, done, trunc, info, prim_log

            steps_made += 1
            
            if last[2] or last[3]:  # done or truncated
                obs, rew, done, trunc, info = last
                info = dict(info or {})
                info["primitives"] = prim_log
                return obs, rew, done, trunc, info, prim_log
        
        obs, rew, done, trunc, info = last
        info = dict(info or {})
        info["primitives"] = prim_log
        
        # [DEBUG] Log if we didn't complete all steps
        if steps_made < fwd_count:
            print(f"[GridAdapter] Only completed {steps_made}/{fwd_count} forward steps (may cause position error)")
        
        return obs, rew, done, trunc, info, prim_log


def retime_trajectory(plan, custom_rollout_logic, act_idx, grid_len: float | None = None):
    """
    Slice a plan action into fixed-length segments in (dx, dz).
    GridActionAdapter will break diagonals into primitives during execution.
    """
    retimed_actions = []
    retimed_task_params = []

    ts = plan.actions[act_idx].active_timesteps
    t = ts[0]

    curr_action = np.array([0.0, 0.0], dtype=float)
    curr_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, ts[0]).copy()
    curr_considered_action = (custom_rollout_logic.get_action_from_plan_act_at_t(plan, act_idx, ts[0]) / 10.0).astype(float)

    desired_len = grid_len

    while t < ts[1]:
        dist_travelled = float(np.linalg.norm(curr_action))
        act_norm = float(np.linalg.norm(curr_considered_action))

        if act_norm + dist_travelled < desired_len:
            curr_action += curr_considered_action
            t += 1
            if t < ts[1]:
                curr_considered_action = (custom_rollout_logic.get_action_from_plan_act_at_t(plan, act_idx, t) / 10.0).astype(float)
        else:
            remainder = dist_travelled + act_norm - desired_len
            if act_norm > 1e-9:
                curr_action += curr_considered_action * ((desired_len - dist_travelled) / act_norm)

            # Don't snap - GridActionAdapter handles diagonal→primitives conversion
            retimed_actions.append(curr_action.copy() * 10.0)
            retimed_task_params.append(curr_task_param.copy())
            curr_task_param -= curr_action.copy()
            curr_action = np.array([0.0, 0.0], dtype=float)

            if act_norm > 1e-9:
                curr_considered_action = curr_considered_action.copy() * (remainder / act_norm)
            else:
                curr_considered_action = np.zeros(2, dtype=float)

            

    # Flush tail without snapping
    retimed_actions.append(curr_action.copy() * 10.0)
    retimed_task_params.append(curr_task_param.copy())
    return retimed_actions, retimed_task_params

# ------------------------------------------------------------
# Rollout a single high-level action (unchanged API)
# ------------------------------------------------------------
DEBUG = False

# rollout_action - remove callback, keep fallback only

# def rollout_action(plan, env, custom_rollout_logic, acts, act_idx,
#                    init_observation, observations, task_hist_arr,
#                    task_params, actions, frames, separate_hl_param=False):
#     """
#     Executes a single action from the plan.
#     Handles:
#     1. Grid Movement (if grid_paths exists)
#     2. Rotation Snapping (if target_rotations exists)
#     3. Atomic Interaction (if action is 'interact')
#     """
#     observation = init_observation
#     acts_list_idx = acts.index(plan.actions[act_idx].name)
#     op_name = plan.actions[act_idx].name
    
#     # Helper to log step data
#     def log_step(action_vec):
#         past_acts_onehot = np.zeros(len(acts), dtype=np.uint8)
#         past_acts_onehot[acts_list_idx] = 1 # Mark current action
        
#         actions.append(action_vec)
#         observations.append(np.concatenate([observation, past_acts_onehot]))
        
#         # Get task param (target loc)
#         t_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, plan.actions[act_idx].active_timesteps[0])
#         task_params.append(t_param)
#         task_hist_arr.append(acts_list_idx)

#     # --- PHASE 1: GRID NAVIGATION (If path exists) ---
#     grid_path = None
#     if hasattr(plan.params['rob'], 'grid_paths') and act_idx in plan.params['rob'].grid_paths:
#         grid_path = plan.params['rob'].grid_paths[act_idx]
#         print(f"[ROLLOUT] Executing BFS path with {len(grid_path)} waypoints for action {act_idx}")
    
#     if grid_path:
#         # Execute BFS path directly (waypoints are already 0.25m steps)
#         for i in range(len(grid_path) - 1):
#             current_wp = np.array(grid_path[i])
#             next_wp = np.array(grid_path[i + 1])
#             dx_dz = next_wp - current_wp  # Delta to next waypoint
            
#             # Log & Execute
#             log_step(dx_dz)
#             new_observation, reward, done, truncated, info = env.step(dx_dz)
            
#             frames.append(env.render())
#             observation = new_observation
#             if done or truncated: break

#     # --- PHASE 2: ROTATION SNAPPING (If defined) ---
#     # Used by 'navigate_to_interact_pose' to face the object at the end
#     if hasattr(plan.params['rob'], 'target_rotations') and act_idx in plan.params['rob'].target_rotations:
#         target_yaw = plan.params['rob'].target_rotations[act_idx]
#         print(f"[ROLLOUT] Snapping rotation to {target_yaw}°")
        
#         if hasattr(env, 'snap_to_rotation'):
#             env.snap_to_rotation(target_yaw)
            
#             # Log this as a "no movement" step just to capture the frame
#             log_step(np.array([0.0, 0.0]))
#             frames.append(env.render())
#             # Update observation after rotation (if render_observation available, otherwise reuse)
#             if hasattr(env, "render_observation"): 
#                 observation = env.render_observation()

#     # --- PHASE 3: ATOMIC INTERACTION ---
#     if op_name == 'interact':
#         print(f"[ROLLOUT] Executing Atomic Interaction")
        
#         if hasattr(env, 'execute_interaction'):
#             success = env.execute_interaction()
            
#             # Log the attempt
#             log_step(np.array([0.0, 0.0]))
#             frames.append(env.render())
            
#             if hasattr(env, "render_observation"): 
#                 observation = env.render_observation()
#         else:
#             print("[ROLLOUT] Error: Env missing execute_interaction method")

#     # --- PHASE 4: IDLE/NO-OPS (For stability) ---
#     num_no_ops = 2
#     past_acts_onehot = np.zeros(len(acts), dtype=np.uint8)
#     past_acts_onehot[-1] = 1 # Mark No-Op
    
#     for _ in range(num_no_ops):
#         observations.append(np.concatenate([observation, past_acts_onehot]))
#         actions.append(np.array([0.0, 0.0], dtype=float))
#         task_params.append(np.array([0.0, 0.0], dtype=float))
#         task_hist_arr.append(task_hist_arr[-1] if len(task_hist_arr) else acts_list_idx)
#         frames.append(env.render())

#     return observation
def rollout_action(plan, env, custom_rollout_logic, acts, act_idx,
                   init_observation, observations, task_hist_arr,
                   task_params, actions, frames, separate_hl_param=False):
    """
    Executes a single action from the plan with 6D compatibility.
    """
    import numpy as np
    
    observation = init_observation
    acts_list_idx = acts.index(plan.actions[act_idx].name)
    op_name = plan.actions[act_idx].name
    ts_start = plan.actions[act_idx].active_timesteps[0]
    ts_end = plan.actions[act_idx].active_timesteps[1]
    
    print(f"\n[ROLLOUT START] Action: {op_name} | Plan Index: {act_idx} | Timesteps: {ts_start}-{ts_end}")

    # --- DEBUG HELPER ---
    def _print_debug_state(label):
        """Extracts true physics state."""
        try:
            x, y, z = 0.0, 0.0, 0.0
            yaw = 0.0
            horizon = 0.0
            is_standing = "Unknown"
            
            if hasattr(env, "controller") and hasattr(env.controller, "last_event"):
                agent_meta = env.controller.last_event.metadata["agent"]
                x = agent_meta["position"]["x"]
                y = agent_meta["position"]["y"]
                z = agent_meta["position"]["z"]
                yaw = agent_meta["rotation"]["y"]
                horizon = agent_meta["cameraHorizon"]
                is_standing = agent_meta["isStanding"]
            elif hasattr(env, "get_robot_pose"):
                x, z, yaw = env.get_robot_pose()
                if hasattr(env, "camera_horizon"):
                    horizon = env.camera_horizon

            print(f"[DEBUG] {label} >>")
            print(f"   ├── Pos (X, Z): ({x:.4f}, {z:.4f})")
            print(f"   ├── Rotation:   {yaw:.2f}°")
            print(f"   ├── Horizon:    {horizon:.2f}° (Pitch)")
            print(f"   └── Standing?:  {is_standing}")
            
            return x, z, yaw, is_standing, horizon
            
        except Exception as e:
            print(f"[DEBUG] ❌ Could not retrieve state for {label}: {e}")
            return 0, 0, 0, False, 0

    # Helper to log step data
    def log_step(action_vec):
        past_acts_onehot = np.zeros(len(acts), dtype=np.uint8)
        past_acts_onehot[acts_list_idx] = 1
        
        actions.append(action_vec)
        
        # [CRITICAL FIX] Ensure observation is flattened and correct length
        obs_flat = np.array(observation).flatten()
        observations.append(np.concatenate([obs_flat, past_acts_onehot]))
        
        t_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, ts_start)
        task_params.append(t_param)
        task_hist_arr.append(acts_list_idx)

    # --- PHASE 1: GRID NAVIGATION ---
    grid_path = None
    if hasattr(plan.params['rob'], 'grid_paths') and act_idx in plan.params['rob'].grid_paths:
        grid_path = plan.params['rob'].grid_paths[act_idx]
        print(f"[ROLLOUT] Executing BFS path with {len(grid_path)} waypoints")
    
    if grid_path:
        # [CRITICAL DEBUG] Print start/end positions
        print(f"[ROLLOUT] Path: START={grid_path[0]}, GOAL={grid_path[-1]}")
        
        for i in range(len(grid_path) - 1):
            current_wp = np.array(grid_path[i])
            next_wp = np.array(grid_path[i + 1])
            dx_dz = next_wp - current_wp
            
            # [DEBUG] Print every 5th waypoint
            if i % 5 == 0:
                print(f"[ROLLOUT] Waypoint {i}/{len(grid_path)-1}: {current_wp} -> {next_wp}, delta={dx_dz}")
            
            log_step(dx_dz)
            
            # [CRITICAL FIX] env.step returns different things depending on adapter
            # Make sure we handle the return value correctly
            result = env.step(dx_dz)
            
            # Handle variable return length (5 or 6 values)
            if len(result) == 6:
                new_observation, reward, done, truncated, info, _ = result
            else:
                new_observation, reward, done, truncated, info = result
            
            # [CRITICAL DEBUG] Check actual position after step
            actual_x, actual_z, *_ = _print_debug_state(f"After Step {i}")
            expected_x, expected_z = next_wp
            error = np.linalg.norm([actual_x - expected_x, actual_z - expected_z])
            
            if error > 0.5:  # 50cm tolerance
                print(f"[ROLLOUT] ⚠️ LARGE ERROR at step {i}: Expected ({expected_x:.2f}, {expected_z:.2f}), "
                      f"Got ({actual_x:.2f}, {actual_z:.2f}), Error={error:.2f}m")

            frames.append(env.render())
            observation = new_observation
            
            if done or truncated:
                print(f"[ROLLOUT] Early termination at waypoint {i}: done={done}, truncated={truncated}")
                break
        
        # [CRITICAL DEBUG] Final position check
        print(f"[ROLLOUT] Navigation complete. Checking final position...")
        final_x, final_z, *_ = _print_debug_state("Navigation End")
        goal_x, goal_z = grid_path[-1]
        final_error = np.linalg.norm([final_x - goal_x, final_z - goal_z])
        print(f"[ROLLOUT] Final position error: {final_error:.3f}m (Goal: {grid_path[-1]}, Actual: ({final_x:.2f}, {final_z:.2f}))")
        
        if final_error > 0.3:
            print(f"[ROLLOUT] ❌ WARNING: Large final position error! This may cause interaction failure.")

    # --- PHASE 2: ROTATION, HORIZON & STANDING SNAPPING ---
    if hasattr(plan.params['rob'], 'target_rotations') and act_idx in plan.params['rob'].target_rotations:
        target_yaw = plan.params['rob'].target_rotations[act_idx]
        target_pitch = 30.0
        if hasattr(plan.params['rob'], 'target_horizons') and act_idx in plan.params['rob'].target_horizons:
            target_pitch = plan.params['rob'].target_horizons[act_idx]
        target_standing = True
        if hasattr(plan.params['rob'], 'target_standing') and act_idx in plan.params['rob'].target_standing:
            target_standing = plan.params['rob'].target_standing[act_idx]
            
        print(f"[ROLLOUT] Snapping: rot={target_yaw}°, horizon={target_pitch}°, standing={target_standing}")
        
        if hasattr(env, 'snap_to_rotation'):
            env.snap_to_rotation(target_yaw, horizon=target_pitch, standing=target_standing)
            _print_debug_state("Post-Snap")

            log_step(np.array([0.0, 0.0]))
            frames.append(env.render())
            if hasattr(env, "render_observation"): 
                observation = env.render_observation()

    # --- PHASE 3: ATOMIC INTERACTION ---
    if op_name == 'interact':
        print(f"\n[ROLLOUT] 🔍 Preparing for Interaction...")
        
        target_name = plan.actions[act_idx].params[1].name
        target_plan_loc = plan.actions[act_idx].params[1].value
        print(f"[DEBUG] Target Object '{target_name}' Plan Loc: {target_plan_loc}")

        rx, rz, ryaw, is_standing, pitch = _print_debug_state("PRE-INTERACT STATE")
        
        log_step(np.array([0.0, 0.0]))
        frames.append(env.render())
        
        if hasattr(env, 'execute_interaction'):
            print(f"[ROLLOUT] Calling env.execute_interaction()...")
            success = env.execute_interaction()
            
            if success:
                print(f"[ROLLOUT] ✅ Interaction SUCCESS")
            else:
                print(f"[ROLLOUT] ❌ Interaction FAILED")
                print(f"[DEBUG] Robot: ({rx:.3f}, {rz:.3f}), Yaw: {ryaw:.1f}°, Pitch: {pitch}°, Standing: {is_standing}")
            
            log_step(np.array([0.0, 0.0]))
            frames.append(env.render())
            
            if hasattr(env, "render_observation"): 
                observation = env.render_observation()
        else:
            print("[ROLLOUT] Error: Env missing execute_interaction method")

    # --- PHASE 4: IDLE/NO-OPS ---
    num_no_ops = 2
    past_acts_onehot = np.zeros(len(acts), dtype=np.uint8)
    past_acts_onehot[-1] = 1 
    
    for _ in range(num_no_ops):
        obs_flat = np.array(observation).flatten()
        observations.append(np.concatenate([obs_flat, past_acts_onehot]))
        actions.append(np.array([0.0, 0.0], dtype=float))
        task_params.append(np.array([0.0, 0.0], dtype=float))
        task_hist_arr.append(task_hist_arr[-1] if len(task_hist_arr) else acts_list_idx)
        frames.append(env.render())

    return observation


# ------------------------------------------------------------
# Planning loop same as before 
# ------------------------------------------------------------
from opentamp.minimal_tamp.backtrack_plan_recursive import (
    read_plan_from_files, run_planner, update_state_with_failure, get_problem_from_abs_state
)
from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum

MAX_REPLAN_ATTEMPTS = 20

# def rollout_and_monitor_plan(ot_objs, env, acts, init_obs,
#                              custom_plan_logic, custom_rollout_logic,
#                              recur_hl=False, label='temp_plan',
#                              separate_hl_param=False, plan_lock=None):

#     start_act = 0
#     replan_attempts = 0
#     current_obs = init_obs

#     import time as _time
#     _plan_start = _time.time()
#     plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, label=label, plan_lock=plan_lock)
#     _plan_elapsed = _time.time() - _plan_start
#     if plan is None:
#         return None, env, {}, []

#     if separate_hl_param:
#         sample_dict = {act: [] for act in acts + ['hl'] + ['hl_param_' + a for a in acts]}
#     else:
#         sample_dict = {act: [] for act in acts + ['hl', 'hl_param']}

#     obs_hist_arr, task_hist_arr, task_param_hist_arr, frame_hist_arr, actions_hist_arr = [], [], [], [], []


#     start_pose = plan.params['rob'].pose[:, 0]
#     print(f"[ROLLOUT] Forcing robot to plan start: {start_pose}")
    
#     # Force Teleport
#     if hasattr(env, "controller") and env.controller:
#         agent = env.controller.last_event.metadata["agent"]
#         env.controller.step(
#             action="TeleportFull",
#             position={"x": float(start_pose[0]), "y": agent["position"]["y"], "z": float(start_pose[1])},
#             rotation=agent["rotation"],
#             standing=agent.get("standing", True),
#             horizon=0
#         )
#     # Sync internal context
#     if hasattr(env, "pln_ctx") and hasattr(env.pln_ctx, "state"):
#         env.pln_ctx.state[:2] = start_pose

#     while True:
#         plan_success = False
#         for act_idx in range(start_act, len(plan.actions)):
#             act = plan.actions[act_idx]
            
#             # DEBUG: Check env.pln_ctx.grid_origin before updating predicates
#             # print(f"[ROLLOUT] Before predicate update - env.pln_ctx.grid_origin: {env.pln_ctx.grid_origin}, type: {type(env.pln_ctx.grid_origin)}")
            
#             for pred in act.preds:
#                 pred['pred'].env = env.pln_ctx

#             if len(act.get_failed_preds(priority=4)) > 0:
#                 print('DEBUG: Rollout failure at action: ', act.name, 'with preds: ', act.get_failed_preds(priority=4))

#             current_obs = rollout_action(
#                 plan, env, custom_rollout_logic, acts, act_idx,
#                 current_obs, obs_hist_arr, task_hist_arr,
#                 task_param_hist_arr, actions_hist_arr, frame_hist_arr,
#                 separate_hl_param=separate_hl_param
#             )

#             env.pln_ctx = custom_rollout_logic.env_step_rollout(env.pln_ctx, plan, act_idx)
            
#             # CRITICAL: Update predicates to point to the NEW env.pln_ctx after it's been updated
#             # This ensures predicates point to the correct environment for the next iteration
#             for pred in act.preds:
#                 pred['pred'].env = env.pln_ctx
            
#             # Check if last action
#             if act_idx == len(plan.actions) - 1:
#                 if hasattr(env.pln_ctx, 'state') and len(env.pln_ctx.state) >= 4:
#                     robot_pos = env.pln_ctx.state[:2]
#                     target_pos = env.pln_ctx.state[2:4]
#                     distance_to_target = np.linalg.norm(robot_pos - target_pos)
#                     plan_success = distance_to_target < 0.5
#                 else:
#                     plan_success = True

#         if plan_success:
#             print('Execution monitoring rolled out successfully! (plan time: %.3fs)' % (_plan_elapsed,))
#             print(len(obs_hist_arr), len(task_hist_arr), len(task_param_hist_arr), len(actions_hist_arr))
#             custom_rollout_logic.sample_pop_hook(
#                 plan, env.pln_ctx, act_idx, acts,
#                 obs_hist_arr, task_hist_arr, task_param_hist_arr, actions_hist_arr, sample_dict
#             )
#             return plan, env, sample_dict, frame_hist_arr
#         else:
#             if replan_attempts >= MAX_REPLAN_ATTEMPTS:
#                 return None, env, sample_dict, frame_hist_arr

#             fail_info = gather_failure_state_at_anum(plan, act_idx)
#             new_abstract_state = update_state_with_failure(fail_info)
#             new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
#             new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
#             ot_objs.prob_str = new_prob_str
#             ot_objs.problem = new_prob
#             start_act = act_idx

#             print('DEBUG: Replanning from failure point in execution monitoring: ', new_abstract_state)
#             plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, init_plan=plan, label=label, plan_lock=plan_lock)
#             if plan is None:
#                 return None, env, sample_dict, frame_hist_arr
#             replan_attempts += 1
            
def produce_plan(domain_file, acts_file, problem_file, acts,
                 custom_plan_logic, custom_rollout_logic, env, pln_ctx,
                 init_obs, recur_hl=False, label='temp_plan',
                 separate_hl_param=False, plan_lock=None):
    
    print("[ROLLOUT_PROCTHOR.PY] Using Procthor rollout_procthor.produce_plan (Procthor mode)")
    ot_objs = read_plan_from_files(domain_file, acts_file, problem_file, pln_ctx, env)
    env.pln_ctx = pln_ctx
    
    # Ensure env.step exists: build adapter on first call
    if not hasattr(env, "step"):
        # Provide a default step that uses GridActionAdapter
        def _compat_step(action_dx_dz):
            if not hasattr(env, "_adapter"):
                env._adapter = GridActionAdapter(
                    grid_step_m=getattr(env, "grid_size", 0.125),
                    rot_step_deg=getattr(env, "rot_step_deg", 90.0),
                )
            return env._adapter.apply_delta(env, action_dx_dz)[:5]
        setattr(env, "step", _compat_step)
        
    # [CRITICAL] This MUST be indented to be part of the function!
    return rollout_and_monitor_plan(
        ot_objs, env, acts, init_obs,
        custom_plan_logic, custom_rollout_logic,
        recur_hl=recur_hl, label=label,
        separate_hl_param=separate_hl_param, plan_lock=plan_lock
    )


def rollout_and_monitor_plan(ot_objs, env, acts, init_obs,
                             custom_plan_logic, custom_rollout_logic,
                             recur_hl=False, label='temp_plan',
                             separate_hl_param=False, plan_lock=None):

    start_act = 0
    replan_attempts = 0
    current_obs = init_obs

    import time as _time
    _plan_start = _time.time()
    plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, label=label, plan_lock=plan_lock)
    _plan_elapsed = _time.time() - _plan_start
    if plan is None:
        return None, env, {}, []

    if separate_hl_param:
        sample_dict = {act: [] for act in acts + ['hl'] + ['hl_param_' + a for a in acts]}
    else:
        sample_dict = {act: [] for act in acts + ['hl', 'hl_param']}

    obs_hist_arr, task_hist_arr, task_param_hist_arr, frame_hist_arr, actions_hist_arr = [], [], [], [], []

    start_pose = plan.params['rob'].pose[:, 0]
    print(f"[ROLLOUT] Forcing robot to plan start: {start_pose}")
    
    # Force Teleport
    if hasattr(env, "controller") and env.controller:
        agent = env.controller.last_event.metadata["agent"]
        env.controller.step(
            action="TeleportFull",
            position={"x": float(start_pose[0]), "y": agent["position"]["y"], "z": float(start_pose[1])},
            rotation=agent["rotation"],
            standing=agent.get("standing", True),
            horizon=0
        )
    # Sync internal context
    if hasattr(env, "pln_ctx") and hasattr(env.pln_ctx, "state"):
        env.pln_ctx.state[:2] = start_pose

    while True:
        plan_success = False
        for act_idx in range(start_act, len(plan.actions)):
            act = plan.actions[act_idx]
            ts_start = act.active_timesteps[0]
            ts_end = act.active_timesteps[1]
            
            # Update predicates to point to current env context
            for pred in act.preds:
                pred['pred'].env = env.pln_ctx

            # ===== CHECK PRECONDITIONS (BEFORE EXECUTION) =====
            # Only check predicates at timestep 0 (preconditions)
            # These must be true BEFORE the action executes
            failed_preconditions = []
            for pred_dict in act.preds:
                pred = pred_dict['pred']
                active_ts = pred_dict.get('active_timesteps', (ts_start, ts_end))
                negated = pred_dict.get('negated', False)
                
                # Check if this is a precondition (active at start)
                if active_ts[0] == ts_start and active_ts[1] == ts_start:
                    # This is a precondition - check it now
                    try:
                        if not pred.test(ts_start, negated=negated):
                            failed_preconditions.append((negated, pred, ts_start))
                    except:
                        # If test fails with exception, consider it a failure
                        failed_preconditions.append((negated, pred, ts_start))
            
            if len(failed_preconditions) > 0:
                print(f'[ROLLOUT] Action {act_idx} ({act.name}) PRECONDITION FAILURE:')
                for neg, pred, t in failed_preconditions:
                    print(f'  - {pred.get_type()} (negated={neg}, ts={t})')
                
                # Trigger replanning
                if replan_attempts >= MAX_REPLAN_ATTEMPTS:
                    print(f'[ROLLOUT] Max replan attempts ({MAX_REPLAN_ATTEMPTS}) reached. Giving up.')
                    return None, env, sample_dict, frame_hist_arr

                fail_info = gather_failure_state_at_anum(plan, act_idx)
                new_abstract_state = update_state_with_failure(fail_info)
                new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
                new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
                ot_objs.prob_str = new_prob_str
                ot_objs.problem = new_prob
                start_act = act_idx

                print(f'[ROLLOUT] Replanning from precondition failure: {new_abstract_state}')
                plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, init_plan=plan, label=label, plan_lock=plan_lock)
                if plan is None:
                    return None, env, sample_dict, frame_hist_arr
                replan_attempts += 1
                break  # Exit the for loop to restart with new plan
            
            # ===== EXECUTE ACTION =====
            print(f"[ROLLOUT] Executing action {act_idx}: {act.name}")
            current_obs = rollout_action(
                plan, env, custom_rollout_logic, acts, act_idx,
                current_obs, obs_hist_arr, task_hist_arr,
                task_param_hist_arr, actions_hist_arr, frame_hist_arr,
                separate_hl_param=separate_hl_param
            )

            # ===== UPDATE MENTAL MODEL =====
            env.pln_ctx = custom_rollout_logic.env_step_rollout(env.pln_ctx, plan, act_idx)

            # [DEBUG] Check env after update
            # print(f"[ROLLOUT LOOP] Post-Update Env ID: {id(env.pln_ctx)}")
            w_ref = getattr(env.pln_ctx, 'wrapper', None)
            if w_ref is None:
                print(f"[ROLLOUT LOOP] 🚨 CRITICAL: Wrapper LOST after env_step_rollout at action {act_idx}!")
            
            # ===== CRITICAL SYNC: Align mental model with REAL controller state =====
            # The mental model (pln_ctx) must reflect the actual robot position
            # so predicates check against reality, not outdated plan positions
            # if hasattr(env, 'controller') and env.controller and hasattr(env, 'pln_ctx'):
            #     try:
            #         actual_pos = env.controller.last_event.metadata["agent"]["position"]
            #         actual_rot = env.controller.last_event.metadata["agent"]["rotation"]
                    
            #         # Update mental model state to match reality
            #         env.pln_ctx.state[0] = float(actual_pos["x"])
            #         env.pln_ctx.state[1] = float(actual_pos["z"])
                    
            #         # Also update the plan parameter to match (for predicate checks)
            #         plan.params['rob'].pose[:, ts_end] = np.array([actual_pos["x"], actual_pos["z"]])
                    
            #         print(f"  [SYNC] Mental model synced to actual position: ({actual_pos['x']:.2f}, {actual_pos['z']:.2f}), rot={actual_rot['y']:.1f}°")
            #     except Exception as e:
            #         print(f"  [SYNC] Warning: Could not sync mental model: {e}")
            
            # Update predicates to point to the UPDATED env.pln_ctx after sync
            for pred in act.preds:
                pred['pred'].env = env.pln_ctx
            
            # ===== CHECK EFFECTS (AFTER EXECUTION) =====
            # Check predicates at end timestep (effects)
            # These should be true AFTER the action executes
            failed_effects = []
            for pred_dict in act.preds:
                pred = pred_dict['pred']
                active_ts = pred_dict.get('active_timesteps', (ts_start, ts_end))
                negated = pred_dict.get('negated', False)
                
                # Check if this is an effect (active at end)
                if active_ts[1] == ts_end and active_ts != (ts_start, ts_start):
                    # This is an effect - check it now
                    try:
                        if not pred.test(ts_end, negated=negated):
                            failed_effects.append((negated, pred, ts_end))
                    except:
                        failed_effects.append((negated, pred, ts_end))
            
            if len(failed_effects) > 0:
                print(f'[ROLLOUT] Action {act_idx} ({act.name}) EFFECT FAILURE:')
                for neg, pred, t in failed_effects:
                    print(f'  - {pred.get_type()} (negated={neg}, ts={t})')
                
                # Trigger replanning
                if replan_attempts >= MAX_REPLAN_ATTEMPTS:
                    print(f'[ROLLOUT] Max replan attempts ({MAX_REPLAN_ATTEMPTS}) reached. Giving up.')
                    return None, env, sample_dict, frame_hist_arr

                fail_info = gather_failure_state_at_anum(plan, act_idx)
                new_abstract_state = update_state_with_failure(fail_info)
                new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
                new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
                ot_objs.prob_str = new_prob_str
                ot_objs.problem = new_prob
                start_act = act_idx

                print(f'[ROLLOUT] Replanning from effect failure: {new_abstract_state}')
                plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, init_plan=plan, label=label, plan_lock=plan_lock)
                if plan is None:
                    return None, env, sample_dict, frame_hist_arr
                replan_attempts += 1
                break  # Exit the for loop to restart with new plan
            
            # ===== CHECK IF PLAN COMPLETE =====
            if act_idx == len(plan.actions) - 1:
                # if hasattr(env.pln_ctx, 'state') and len(env.pln_ctx.state) >= 4:
                #     robot_pos = env.pln_ctx.state[:2]
                #     target_pos = env.pln_ctx.state[2:4]
                #     print(robot_pos)
                #     print(target_pos)
                #     distance_to_target = np.linalg.norm(robot_pos - target_pos)
                #     print(distance_to_target)
                #     plan_success = distance_to_target < 2.0
                    
                #     if not plan_success:
                #         print(f'[ROLLOUT] Plan completed but robot-target distance {distance_to_target:.2f}m > 2.0m threshold')
                # else:
                plan_success = True

        if plan_success:
            print(f'[ROLLOUT] ✓ Plan executed successfully! (plan time: {_plan_elapsed:.3f}s)')
            print(f'[ROLLOUT] Collected {len(obs_hist_arr)} observations, {len(actions_hist_arr)} actions')
            custom_rollout_logic.sample_pop_hook(
                plan, env.pln_ctx, act_idx, acts,
                obs_hist_arr, task_hist_arr, task_param_hist_arr, actions_hist_arr, sample_dict
            )
            return plan, env, sample_dict, frame_hist_arr
        
        # If we completed all actions but didn't achieve success
        elif act_idx == len(plan.actions) - 1:
            if replan_attempts >= MAX_REPLAN_ATTEMPTS:
                print(f'[ROLLOUT] Max replan attempts reached. Final distance check failed.')
                return None, env, sample_dict, frame_hist_arr
            
            # Replan from last action
            fail_info = gather_failure_state_at_anum(plan, act_idx)
            new_abstract_state = update_state_with_failure(fail_info)
            new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
            new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
            ot_objs.prob_str = new_prob_str
            ot_objs.problem = new_prob
            start_act = act_idx

            print(f'[ROLLOUT] Replanning from distance check failure')
            plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, init_plan=plan, label=label, plan_lock=plan_lock)
            if plan is None:
                return None, env, sample_dict, frame_hist_arr
            replan_attempts += 1
            