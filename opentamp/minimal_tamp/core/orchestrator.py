import os
import time
import shutil
import json
import multiprocessing as mp
import importlib
import numpy as np
import torch
from typing import List, Dict, Any, Optional

from .config import TAMPConfig
from .metrics import get_metric

from opentamp.minimal_tamp.multithreading import _OTManager
from opentamp.minimal_tamp.threadsafe_datasets import ThreadSafeDataset, ThreadSafeTrajectoryDataset
from opentamp.minimal_tamp.rollout import produce_plan
from opentamp.minimal_tamp.servers import save_gif, is_recurrent_model, analyze_training_results, PlanServer, TrainServer, RolloutServer, plot_training_curves
from opentamp.minimal_tamp.servers import rollout_policy_hlrepredict

from opentamp.minimal_tamp.core.env_registry import load_env_class, load_plan_logic_class, load_rollout_logic_class, load_plan_context_method, get_env_kwargs
from opentamp.minimal_tamp.core.planner_strategy import load_planner_strategy_from_config
from opentamp.minimal_tamp.core.task_loader import load_task_loader_from_config


def _smoke_nav2d_force_target_seen(env, obs):
    """For Nav2DRoomsEnv with unseen_targ + prior block, set all prior is_visited True (matches post-sighting)."""
    if not getattr(env, "unseen_targ", False):
        return obs
    get_state = getattr(env, "get_state", None)
    reset_to_state = getattr(env, "reset_to_state", None)
    if get_state is None or reset_to_state is None:
        return obs
    from opentamp.minimal_tamp.nav_2d_domain_belief.plan_logic import _prior_layout_from_state

    state = np.asarray(get_state(), dtype=np.float64).copy()
    layout = _prior_layout_from_state(state)
    if layout is None:
        return obs
    map_end, n_prior, particle_dim, prior_end = layout
    v0 = map_end + 1 + n_prior * particle_dim
    state[v0:prior_end] = 1.0
    new_obs, _ = reset_to_state(state)
    return new_obs


def _assert_no_nan_in_arrays(obj, path="root"):
    """Recursively assert that no numpy array in obj contains NaN. Raises AssertionError if any found."""
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating):
            has_nan = np.isnan(obj).any()
            assert not has_nan, f"NaN found in np.array at {path} (shape={obj.shape}, dtype={obj.dtype})"
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_nan_in_arrays(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_in_arrays(v, f"{path}[{repr(k)}]")
        return


class TAMPOrchestrator:

    """
    Orchestrates the TAMP system execution based on a TAMPConfig.
    Handles process management, experiment setup, and phase execution.
    """
    
    def __init__(self, config: TAMPConfig):
        self.config = config
        self.manager: Optional[_OTManager] = None
        self.trial_path: str = ""
        self.shared_datasets = {}
        self.processes = []
        self.start_time = 0.0
        
    def setup(self):
        """Initialize experiment directory, manager, and resources."""
        # 1. Setup Directory Structure
        base_path = os.path.join('experiment_logs', self.config.trial_name)
        trial_num = 0
        self.trial_path = f"{base_path}_{trial_num}"
        while os.path.exists(self.trial_path):
            trial_num += 1
            self.trial_path = f"{base_path}_{trial_num}"
            
        os.makedirs(self.trial_path, exist_ok=True)
        os.makedirs(os.path.join(self.trial_path, 'weights'), exist_ok=True)
        os.makedirs(os.path.join(self.trial_path, 'GIFs'), exist_ok=True)
        
        print(f"Initialized trial at: {self.trial_path}")
        
        # 2. Save Config
        self.config.save(os.path.join(self.trial_path, 'config.json'))
        
        # 3. Code Snapshot
        self._save_code_snapshot()
        
        # 4. Start Multiprocessing Manager
        mp.set_start_method('spawn', force=True)
        self.manager = _OTManager()
        self.manager.start()
        
        self.start_time = time.time()
        
    def _save_code_snapshot(self):
        """Save a snapshot of the minimal_tamp source code."""
        # Assuming we are running from the workspace root
        source_dir = "opentamp/minimal_tamp"
        dest_dir = os.path.join(self.trial_path, "code_snapshot")
        if os.path.exists(source_dir):
            shutil.copytree(source_dir, dest_dir, ignore=shutil.ignore_patterns('*.pyc', '__pycache__', 'experiment_logs'))
            print("Saved code snapshot.")
        else:
            print(f"Warning: Could not find source dir {source_dir} to snapshot.")

    @staticmethod
    def _clear_directory_contents(dir_path):
        """Remove all existing files/subdirectories from a directory."""
        if not os.path.isdir(dir_path):
            return
        for entry in os.listdir(dir_path):
            entry_path = os.path.join(dir_path, entry)
            try:
                if os.path.isdir(entry_path) and not os.path.islink(entry_path):
                    shutil.rmtree(entry_path)
                else:
                    os.remove(entry_path)
            except FileNotFoundError:
                pass

    def _init_shared_datasets(self, acts):
        """Initialize shared datasets for multiprocessing."""
        if not self.manager:
            raise RuntimeError("Manager not started")
            
        validation_split = 0.2 # default
        batch_size = self.config.training.batch_size
        batch_size_recur = self.config.training.batch_size_recur
        vararg_config = getattr(self.config.training, 'vararg_config', None)
        buffer_size_recur = getattr(self.config.training, 'buffer_size_recur', 2000)
        buffer_size = getattr(self.config.training, 'buffer_size', 40000)
        trajectory_buffer_size = getattr(self.config.training, 'trajectory_buffer_size', 500)
        memmap_dir = getattr(self.config.training, 'memmap_dir', None)
        if vararg_config is not None:
            self.config.model_dict['hl'].vararg_config = vararg_config
        if memmap_dir is None:
            raise ValueError("memmap_dir must be set in config.training")
        memmap_dir = os.path.abspath(os.path.expanduser(memmap_dir))
        os.makedirs(memmap_dir, exist_ok=True)
        if os.listdir(memmap_dir):
            print(f"Clearing existing dataset memmaps from: {memmap_dir}")
            self._clear_directory_contents(memmap_dir)

        def _make_dataset(policy_name, model, max_size, batch_size):
            return ThreadSafeDataset(
                self.manager,
                max_size=max_size,
                device="cpu",
                batch_size=batch_size,
                validation_split=validation_split,
                model_save_path=os.path.join(self.trial_path, "weights"),
                policy_name=policy_name,
                img_prefix=self.config.img_prefix,
                model=model,
                vararg_config=vararg_config,
                memmap_dir=memmap_dir,
            )

        # Populate shared_datasets
        # Assuming self.config.model_dict is populated by the suite
        models = self.config.model_dict
        
        if 'hl' in models:
            if is_recurrent_model(models['hl']):
                self.shared_datasets['hl'] = _make_dataset('hl', models['hl'], buffer_size_recur, batch_size_recur)
            else:
                self.shared_datasets['hl'] = _make_dataset('hl', models['hl'], buffer_size, batch_size)
        
        # HL Param
        if self.config.separate_hl_param:
            for act in acts:
                key = 'hl_param_' + act
                if key in models:
                    if is_recurrent_model(models[key]):
                        self.shared_datasets[key] = _make_dataset(key, models[key], buffer_size_recur, batch_size_recur)
                    else:
                        self.shared_datasets[key] = _make_dataset(key, models[key], buffer_size, batch_size)
        else:
            if 'hl_param' in models:
                if is_recurrent_model(models['hl_param']):
                    self.shared_datasets['hl_param'] = _make_dataset('hl_param', models['hl_param'], buffer_size_recur, batch_size_recur)
                else:
                    self.shared_datasets['hl_param'] = _make_dataset('hl_param', models['hl_param'], buffer_size, batch_size)

        # Low level actions
        for act in acts:
            if act in models:
                self.shared_datasets[act] = _make_dataset(act, models[act], buffer_size, batch_size)

        self.trajectory_dataset = ThreadSafeTrajectoryDataset(self.manager, max_trajectories=trajectory_buffer_size)

    @staticmethod
    def _join_with_timeout(proc, label, timeout=60):
        try:
            proc.join(timeout)
            if proc.is_alive():
                print(f"{label} (pid={proc.pid}) did not exit within {timeout}s; terminating...")
                try:
                    proc.terminate()
                except Exception as e:
                    print(f"Error terminating {label}: {e}")
                proc.join(10)
                if proc.is_alive():
                    print(f"{label} (pid={proc.pid}) still alive; killing...")
                    try:
                        if hasattr(proc, 'kill'):
                            proc.kill()
                        else:
                            import os, signal
                            os.kill(proc.pid, signal.SIGKILL)
                    except Exception as e:
                        print(f"Error killing {label}: {e}")
                    proc.join(5)
        except Exception as e:
            print(f"Error joining {label}: {e}")

    def run_full_phase(self):
        """Execute the full TAMP lifecycle (Plan, Train, Rollout)."""
        print("Starting Full TAMP Phase...")
        
        # Load Acts
        with open(self.config.env.acts_file, 'r') as f:
            acts_data = json.load(f)
            acts = list(acts_data.keys())
            
        # Init Datasets
        self._init_shared_datasets(acts)
        
        # Locks
        plan_lock = mp.Lock()
        model_locks = {k: mp.Lock() for k in self.config.model_dict}
        
        # Flags
        plan_flags = [self.manager.Value('b', True) for _ in range(self.config.num_plan_servers)]
        train_flags = [self.manager.Value('b', True) for _ in range(len(self.shared_datasets))]
        rollout_flags = [self.manager.Value('b', True) for _ in range(self.config.num_rollout_servers)]
        
        # 1. Plan Servers
        plan_servers = []
        for i in range(self.config.num_plan_servers):
            # PlanServer signature: (config, acts, shared_datasets, trajectory_dataset, recur_hl, idx, separate_hl_param, plan_lock, model_locks, model_save_path, running_flag, time_before_train, ...)
            ps = PlanServer(
                self.config,
                acts,
                self.shared_datasets,
                self.trajectory_dataset,
                recur_hl=self.config.recur_hl,
                idx=i,
                separate_hl_param=self.config.separate_hl_param,
                plan_lock=plan_lock,
                model_locks=model_locks,
                model_save_path=os.path.join(self.trial_path, "weights"),
                running_flag=plan_flags[i],
                time_before_train=self.config.time_before_train,
                time_before_rollout=self.config.time_before_rollout,
                time_before_feedback=self.config.time_before_feedback,
                total_run_time=self.config.total_run_time,
                start_time=self.start_time
            )
            plan_servers.append(ps)
            
        # 2. Train Servers
        train_servers = []
        for i, (policy, ds) in enumerate(self.shared_datasets.items()):
            # LSTM training on GPU 0; non-recurrent (e.g. MLP) training on GPU 1 when available.
            num_gpus = self.config.num_gpus
            model = self.config.model_dict[policy]
            if is_recurrent_model(model):
                device_id = 0 if (isinstance(num_gpus, int) and num_gpus >= 1) else None
            else:
                if isinstance(num_gpus, int) and num_gpus >= 2:
                    device_id = 1
                elif isinstance(num_gpus, int) and num_gpus >= 1:
                    device_id = 0
                else:
                    device_id = None
            
            ts = TrainServer(
                self.config.model_dict[policy],
                ds,
                policy,
                model_save_path=os.path.join(self.trial_path, "weights"),
                project_name=self.config.trial_name,
                model_lock=model_locks[policy],
                running_flag=train_flags[i],
                manager=self.manager,
                time_before_train=self.config.time_before_train,
                time_before_rollout=self.config.time_before_rollout,
                time_before_feedback=self.config.time_before_feedback,
                total_run_time=self.config.total_run_time,
                device_id=device_id,
                start_time=self.start_time,
                num_acts=len(acts)
            )
            train_servers.append(ts)
            
        # 3. Rollout Servers
        # Half break early and push to trajectory_dataset; half do full rollouts for metrics
        rollout_servers = []
        for i in range(self.config.num_rollout_servers):
            # All rollout processes use the second GPU (index 1) when available.
            num_gpus = self.config.num_gpus
            device_id = 1 if (isinstance(num_gpus, int) and num_gpus >= 2) else None
            break_early_for_trajectory = (i % 2 == 1)  # odd indices: break early + push to trajectory

            rs = RolloutServer(
                self.config,
                model_save_path=os.path.join(self.trial_path, "weights"),
                acts=acts,
                shared_datasets=self.shared_datasets,
                rollout_interval=self.config.rollout.interval,
                trajectory_dataset=self.trajectory_dataset,
                recur_hl=self.config.recur_hl,
                idx=i,
                model_locks=model_locks,
                separate_hl_param=self.config.separate_hl_param,
                running_flag=rollout_flags[i],
                time_before_train=self.config.time_before_train,
                time_before_rollout=self.config.time_before_rollout,
                time_before_feedback=self.config.time_before_feedback,
                total_run_time=self.config.total_run_time,
                device_id=device_id,
                start_time=self.start_time,
                break_early_for_trajectory=break_early_for_trajectory
            )
            rollout_servers.append(rs)
            
        # --- Start Processes ---
        procs = []
        
        # Start Plan Servers
        print("Starting Plan Servers...")
        for ps in plan_servers:
            p = mp.Process(target=ps.run)
            p.start()
            procs.append(p)
            
        # Wait for Train (scheduled time or all policy train buffers full)
        self._wait_until_training_phase()
        
        # Freeze normalization updates across all datasets at train start
        # try:
        #     for _ds in self.shared_datasets.values():
        #         if hasattr(_ds, 'freeze_normalization') and _ds.freeze_normalization is not None:
        #             _ds.freeze_normalization.value = True
        # except Exception:
        #     pass

        # Start Train Servers
        print("Starting Train Servers...")
        for ts in train_servers:
            p = mp.Process(target=ts.run)
            p.start()
            procs.append(p)
            
        # Wait for Rollout
        self._wait_until(self.config.time_before_rollout, "Rollout")
        
        # Start Rollout Servers
        print("Starting Rollout Servers...")
        for rs in rollout_servers:
            p = mp.Process(target=rs.run)
            p.start()
            procs.append(p)
            
        # Wait for Finish
        self._wait_until(self.config.total_run_time, "Completion")
        
        print("Stopping all servers...")
        for f in plan_flags + train_flags + rollout_flags:
            f.value = False
        
        num_plan = len(plan_servers)
        num_train = len(train_servers)
        num_rollout = len(rollout_servers)
        
        current_idx = 0
        for i in range(num_plan):
            if current_idx < len(procs):
                self._join_with_timeout(procs[current_idx], f"PlanServer[{i}]")
                if procs[current_idx].exitcode is not None and procs[current_idx].exitcode != 0:
                    print(f"PlanServer[{i}] exited with code {procs[current_idx].exitcode}")
                current_idx += 1
                
        for i in range(num_train):
            if current_idx < len(procs):
                self._join_with_timeout(procs[current_idx], f"TrainServer[{i}]")
                if procs[current_idx].exitcode is not None and procs[current_idx].exitcode != 0:
                    print(f"TrainServer[{i}] exited with code {procs[current_idx].exitcode}")
                current_idx += 1
                
        for i in range(num_rollout):
            if current_idx < len(procs):
                self._join_with_timeout(procs[current_idx], f"RolloutServer[{i}]")
                if procs[current_idx].exitcode is not None and procs[current_idx].exitcode != 0:
                    print(f"RolloutServer[{i}] exited with code {procs[current_idx].exitcode}")
                current_idx += 1
                
        # Free dataset-backed memmap buffers now that all processes are done
        try:
            for ds in self.shared_datasets.values():
                try:
                    ds.free_shared_memory()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            self.manager.shutdown()
        except Exception:
            pass

        # Run final rollouts with the trained model
        EnvClass = load_env_class(self.config.env.env_type)
        env = EnvClass(**get_env_kwargs(self.config.env))
        stats_dicts = []
        for i in range(self.config.rollout.num_rollouts):
            _, _, _, _, _, stats_dict = rollout_policy_hlrepredict(self.config, self.trial_path + "/weights", acts, env, i, animate_path=self.trial_path + "/GIFs", recur_hl=self.config.recur_hl, separate_hl_param=self.config.separate_hl_param, break_early=False)
            stats_dicts.append(stats_dict)

        # Save stats_dicts to a JSON file
        with open(os.path.join(self.trial_path, 'stats_dicts.json'), 'w') as f:
            stats_dicts = [{k: v for k, v in stats_dict.items() 
                                    if not k.startswith('earliest_event') and k != 'inputs_for_earliest_fail_event' and k != 'earliest_success_idx' and k != 'hl_actions_history' and k != 'hl_param_history' and k != 'hl_inputs_history' and k != 'hl_selected_objects_history'} for stats_dict in stats_dicts]
            json.dump(stats_dicts, f)

        print('Wrote stats_dicts to ', os.path.join(self.trial_path, 'stats_dicts.json'))

        # Create training analysis plots
        print("Creating training analysis plots...")
        weights_dir = os.path.join(self.trial_path, "weights")
        plots_dir = os.path.join(self.trial_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        # Plot training curves for each policy
        for policy_name in self.shared_datasets.keys():
            losses_path = os.path.join(weights_dir, f"{policy_name}_training_losses.pkl")
            if os.path.exists(losses_path):
                plot_save_path = os.path.join(plots_dir, f"{policy_name}_training_curves.png")
                plot_training_curves(losses_path, plot_save_path)
        
        print("Training analysis complete.")

                
    def _wait_until(self, target_elapsed, phase_name):
        """Sleep until elapsed time reaches target."""
        while True:
            elapsed = time.time() - self.start_time
            remaining = target_elapsed - elapsed
            if remaining <= 0:
                break
            minutes = int(remaining // 60)
            seconds = int(remaining % 60)
            print(f"Waiting for {phase_name}: {minutes}m {seconds}s remaining...")
            time.sleep(min(10, remaining))

    def _train_buffer_capacity(self, ds: ThreadSafeDataset) -> int:
        """Effective train ring capacity (matches ThreadSafeDataset write path)."""
        try:
            ds._attach_arrays_if_needed()
            if ds._state_arr is not None:
                return int(ds._state_arr.shape[0])
        except Exception:
            pass
        return int(ds.max_size)

    def _all_shared_train_buffers_full(self) -> bool:
        """True when every shared policy dataset's train buffer has reached capacity."""
        if not self.shared_datasets:
            return False
        for ds in self.shared_datasets.values():
            cap = self._train_buffer_capacity(ds)
            if int(ds._filled_train.value) < cap:
                return False
        return True

    def _wait_until_training_phase(self):
        """
        Block until the scheduled training start time, or until all shared train buffers are full
        (whichever comes first), then start TrainServer processes.
        """
        target = self.config.time_before_train
        phase_name = "Training"
        while True:
            elapsed = time.time() - self.start_time
            if elapsed >= target:
                print(f"Starting {phase_name}: reached time_before_train ({target}s elapsed).")
                break
            if self._all_shared_train_buffers_full():
                saved = target - elapsed
                fills = [
                    f"{name}={int(ds._filled_train.value)}/{self._train_buffer_capacity(ds)}"
                    for name, ds in self.shared_datasets.items()
                ]
                print(
                    f"[Orchestrator] Breaking early: all train buffers full before "
                    f"time_before_train ({elapsed:.1f}s of {target}s; ~{saved:.1f}s saved). "
                    f"Buffers: {', '.join(fills)}"
                )
                print(f"Starting {phase_name} (early buffer trigger).")
                break
            remaining = target - elapsed
            minutes = int(remaining // 60)
            seconds = int(remaining % 60)
            fills = []
            for name, ds in self.shared_datasets.items():
                cap = self._train_buffer_capacity(ds)
                fills.append(f"{name}={int(ds._filled_train.value)}/{cap}")
            print(
                f"Waiting for {phase_name}: {minutes}m {seconds}s remaining "
                f"(or all buffers full: {', '.join(fills)})..."
            )
            time.sleep(min(10.0, remaining, max(0.1, target - elapsed)))

    def run_planning_phase(self):
        """Execute the planning-only phase."""
        print(f"Starting Planning Phase ({self.config.planning.num_plans} plans)...")
        
        metrics = [get_metric(name) for name in self.config.planning.metrics]
        
        # Load Env
        EnvClass = load_env_class(self.config.env.env_type)
        env = EnvClass(**get_env_kwargs(self.config.env))
        
        # We need acts list - assume it comes from file specified in config
        with open(self.config.env.acts_file, 'r') as f:
            acts_data = json.load(f)
            acts = list(acts_data.keys())
        
        get_plan_ctx = load_plan_context_method(self.config.env.plan_context_type)
        custom_plan_logic = load_plan_logic_class(self.config.env.plan_logic_type)()
        record_data_for_debug = getattr(self.config.planning, 'record_data_for_debug', False)
        custom_rollout_logic = None
        if record_data_for_debug:
            custom_rollout_logic = load_rollout_logic_class(self.config.env.rollout_logic_type)()
        planner_strategy = load_planner_strategy_from_config(self.config)
        task_loader = load_task_loader_from_config(self.config)

        results = []
        
        for i, task in enumerate(task_loader.iter_tasks(limit=self.config.planning.num_plans)):
            print(f"Plan attempt {i+1}/{self.config.planning.num_plans}")
            obs, _ = task_loader.reset_env_for_task(env, task)
            
            pln_ctx = task_loader.build_plan_context(
                env,
                task,
                get_plan_ctx,
                trajectory=None,
                model_save_path=os.path.join(self.trial_path, "weights"),
                acts=acts,
                config=self.config,
                model_locks=None,
            )
            
            start_ts = time.time()
            plan, plan_ctx, samples, frames = produce_plan(
                self.config.env.domain_file,
                self.config.env.acts_file,
                self.config.env.problem_file,
                acts,
                custom_plan_logic,
                env,
                pln_ctx,
                obs,
                custom_rollout_logic=custom_rollout_logic,
                recur_hl=self.config.recur_hl,
                separate_hl_param=self.config.separate_hl_param,
                save_frames=True,
                record_data=record_data_for_debug,
                planner_strategy=planner_strategy
            )
            duration = time.time() - start_ts

            is_success = env.is_success() if (plan is not None and hasattr(env, 'is_success')) else (None if plan is None else True)
            print(f"Plan is_success: {is_success}")

            if record_data_for_debug:
                if samples:
                    breakpoint()
                    _assert_no_nan_in_arrays(samples, "samples")
                if frames:
                    breakpoint()
                    _assert_no_nan_in_arrays(frames, "frames")
            
            # Update Metrics
            step_data = {
                "success": plan is not None,
                "duration": duration,
                "plan_length": len(plan.actions) if plan else 0
            }
            for m in metrics: m.update(step_data)
            
            # Save GIF
            if self.config.planning.save_gifs and frames:
                gif_path = os.path.join(self.trial_path, 'GIFs', f'plan_{i}.gif')
                save_gif(frames, os.path.dirname(gif_path), i) # save_gif appends filename logic, might need adjustment
                # save_gif signature: (frames, folder, idx) -> saves as folder/array{idx}.gif
                
            if plan:
                print("Plan found!")
                if self.config.planning.debug_breakpoint:
                    breakpoint()
            else:
                print("Plan failed.")
                
        # Compute and Save Stats
        stats = {m.name: m.compute() for m in metrics}
        with open(os.path.join(self.trial_path, 'planning_stats.json'), 'w') as f:
            json.dump(stats, f, indent=4)
        print("Planning stats saved.")
        
        try:
            if hasattr(env, 'close'):
                env.close()
        except Exception:
            pass
        
    def cleanup(self):
        """Cleanup resources."""
        if self.manager:
            try:
                self.manager.shutdown()
            except Exception:
                pass
