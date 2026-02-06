import torch
import sys
import numpy as np
import os
import time
import json
import multiprocessing as mp
import gc
import glob

# Import shared constants
from opentamp.minimal_tamp.constants import (
    MAX_POLICY_TIMESTEP,
    GLOBAL_MEMORY_FRACTION_TRAINING_HL,
    GLOBAL_MEMORY_FRACTION_TRAINING_LL,
    ADD_NOOP,
    BACKWARD_SAMPLE
)

from opentamp.minimal_tamp.rollout import produce_plan, produce_symbolic_plan

# Import new modules
from opentamp.minimal_tamp.multithreading import _OTManager
from opentamp.minimal_tamp.threadsafe_datasets import ThreadSafeDataset, ThreadSafeTrajectoryDataset
from opentamp.minimal_tamp.servers import (
    PlanServer,
    RolloutServer,
    TrainServer,
    rollout_policy_hlrepredict,
    save_gif,
    plot_training_curves,
    is_recurrent_model
)

mp.set_start_method('spawn', force=True)

print('BACKWARD_SAMPLE', BACKWARD_SAMPLE)

def run_tamp(config_path=None, plan_only=False, symbolic_plan_only=False, load_checkpoint=None, plot_training_path=None):
    """
    Main function to run the imitated TAMP system.
    
    This function:
    1. Loads the configuration
    2. Creates server instances
    3. Runs the planning, training, and rollout phases
    4. Handles cleanup on completion or interruption
    
    Args:
        config_path: Path to configuration module (default: None)
        plan_only: Whether to only run planning (default: False)
        load_checkpoint: Path to a checkpoint directory to load policy from (default: None)
    """
    import importlib
    config_module = importlib.import_module(config_path)
    config = config_module.get_config()
    num_rollouts = config.get('num_rollouts', 20)
    num_plan_servers = config.get('num_plan_servers', 8)
    num_rollout_servers = config.get('num_rollout_servers', 8)
    time_before_train = config.get('time_before_train', 1 * 60)  # seconds
    time_before_rollout = config.get('time_before_rollout', 2 * 60)  # seconds
    time_before_feedback = config.get('time_before_feedback', 3 * 60)  # seconds
    total_run_time = config.get('total_run_time', 5 * 60)  # seconds
    recur_hl = config.get('recur_hl', False)
    use_cuda = config.get('use_cuda_if_avail', True)
    device = torch.device("cuda" if use_cuda else "cpu")
    batch_size = config.get('batch_size', 64)
    batch_size_recur = config.get('batch_size_recur', 8)
    learning_rate = config.get('learning_rate', 0.001)
    separate_hl_param = config.get('separate_hl_param', False)
    img_prefix = config.get('img_prefix', None)
    num_gpus = config.get('num_gpu', 1)

    env = config['sim_cls']()

    # Read the domain file and extract action keys
    import json
    
    try:
        with open(config['acts_file'], 'r') as f:
            acts_data = json.load(f)
            if ADD_NOOP:
                acts = list(acts_data.keys()) + ['no-op']
            else:
                acts = list(acts_data.keys())
        print(f"Successfully loaded {len(acts)} actions from domain file")
    except Exception as e:
        print(f"Error loading domain file: {e}")
        acts = []

    # If loading from checkpoint, just run rollouts and exit
    if load_checkpoint:
        print(f"Loading checkpoint from: {load_checkpoint}")
        checkpoint_path = os.path.join('experiment_logs', load_checkpoint.replace('.', '_'))
        
        if not os.path.exists(checkpoint_path):
            print(f"Error: Checkpoint directory {checkpoint_path} does not exist.")
            return
            
        weights_path = os.path.join(checkpoint_path, "weights")
        if not os.path.exists(weights_path):
            print(f"Error: Weights directory {weights_path} does not exist.")
            return
            
        # Create a directory for the rollout GIFs
        rollout_gif_path = os.path.join(checkpoint_path, "rollout_GIFs")
        os.makedirs(rollout_gif_path, exist_ok=True)
        
        print(f"Running {num_rollouts} rollouts using loaded policy...")
        stats_dicts = []
        for i in range(num_rollouts):
            print(f"Rollout {i+1}/{num_rollouts}")
            _, _, _, _, _, stats_dict = rollout_policy_hlrepredict(config, weights_path, acts, env, i, animate_path=rollout_gif_path, recur_hl=recur_hl, separate_hl_param=separate_hl_param)

            filtered_stats = {k: v for k, v in stats_dict.items() 
                                if not k.startswith('earliest_event') and k != 'inputs_for_earliest_fail_event'}
            stats_dicts.append(filtered_stats)

        # Save stats_dicts to a JSON file
        with open(os.path.join(checkpoint_path, 'stats_dicts.json'), 'w') as f:
            json.dump(stats_dicts, f)

        print('Wrote stats_dicts to ', os.path.join(checkpoint_path, 'stats_dicts.json'))

        print("Rollouts complete.")
        return
    
    if plot_training_path:
        # Find all training loss files in the weights subdirectory
        experiment_path = os.path.join('experiment_logs', plot_training_path.replace('.', '_'))
        weights_dir = os.path.join(experiment_path, "weights")
        import glob
        loss_files = glob.glob(os.path.join(weights_dir, "*_training_losses.pkl"))
        
        if not loss_files:
            print("No training loss files found in weights directory")
            return
        
        print(f"Found {len(loss_files)} training loss files")
        
        # Create plots directory
        plots_dir = os.path.join(experiment_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        # Create plots for each policy
        for loss_file in loss_files:
            policy_name = os.path.basename(loss_file).replace("_training_losses.pkl", "")
            plot_save_path = os.path.join(plots_dir, f"{policy_name}_training_curves.png")
            plot_training_curves(loss_file, plot_save_path)
            print(f"Created plot for {policy_name}: {plot_save_path}")
        
        return

    # Create a unique trial directory path
    trial_name = config.get('trial_name', 'experiment')
    base_path = os.path.join('experiment_logs', trial_name)
    
    # Check if directory exists and increment number if needed
    trial_num = 0
    trial_path = f"{base_path}_{trial_num}"
    
    while os.path.exists(trial_path):
        trial_num += 1
        trial_path = f"{base_path}_{trial_num}"
    
    # Create main trial directory and subdirectories
    os.makedirs(trial_path, exist_ok=True)
    os.makedirs(os.path.join(trial_path, 'weights'), exist_ok=True)
    os.makedirs(os.path.join(trial_path, 'GIFs'), exist_ok=True)
    
    print(f"Created trial directory at: {trial_path}")

    if plan_only:
        env = config['sim_cls']()
        init_obs = env.reset()[0]
        pln_ctx = config['pln_ctx_method'](env, trajectory=None, model_save_path=trial_path + "/weights", acts=acts, config=config, model_locks=None)
        plan, plan_ctx, samples, frames = produce_plan(
            config['domain_file'], 
            config['acts_file'], 
            config['problem_file'], 
            acts, 
            config['custom_plan_logic_cls'](), 
            config['custom_rollout_logic_cls'](), 
            env,
            pln_ctx,
            init_obs,
            recur_hl=recur_hl,
            separate_hl_param=separate_hl_param,
            save_frames=True
        )

        if plan is None:
            print("PLAN UNSOLVABLE")
            return

        if frames:
            save_gif(frames, trial_path + "/GIFs", 0)
            
        breakpoint()
        return 
    
    elif symbolic_plan_only:
        env = config['sim_cls']()
        init_obs = env.reset()[0]
        pln_ctx = config['pln_ctx_method'](env, trajectory=None, model_save_path=trial_path + "/weights", acts=acts, config=config, model_locks=None)
        plan = produce_symbolic_plan(config['domain_file'], config['acts_file'], config['problem_file'], pln_ctx, env)
        breakpoint()
        return

    # set the hl policy varargs
    if config.get('vararg_config', None) is not None:
        config['model_dict']['hl'].vararg_config = config['vararg_config']

    # --- Multiprocessing Manager for shared objects ---
    manager = _OTManager()
    manager.start()

    # Create shared datasets using manager.dict (for inter-process sharing)
    validation_split = config.get('validation_split', 0.2)
    shared_datasets = {}
    if is_recurrent_model(config['model_dict']['hl']):
        shared_datasets['hl'] = ThreadSafeDataset(manager, max_size=2000, device="cpu", batch_size=batch_size_recur, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl', img_prefix=img_prefix, model=config['model_dict']['hl'], vararg_config=config['vararg_config'])
    else:
        shared_datasets['hl'] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl', img_prefix=img_prefix, model=config['model_dict']['hl'], vararg_config=config['vararg_config'])
    if separate_hl_param:
        for act in acts:
            if is_recurrent_model(config['model_dict']['hl_param_' + act]):
                shared_datasets['hl_param_' + act] = ThreadSafeDataset(manager, max_size=2000, device="cpu", batch_size=batch_size_recur, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param_' + act, img_prefix=img_prefix, model=config['model_dict']['hl_param_' + act], vararg_config=config['vararg_config'])
            else:
                shared_datasets['hl_param_' + act] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param_' + act, img_prefix=img_prefix, model=config['model_dict']['hl_param_' + act], vararg_config=config['vararg_config'])
    else:
        if is_recurrent_model(config['model_dict']['hl_param']):
            shared_datasets['hl_param'] = ThreadSafeDataset(manager, max_size=2000, device="cpu", batch_size=batch_size_recur, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param', img_prefix=img_prefix, model=config['model_dict']['hl_param'], vararg_config=config['vararg_config'])
        else:
            shared_datasets['hl_param'] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param', img_prefix=img_prefix, model=config['model_dict']['hl_param'], vararg_config=config['vararg_config'])
    
    for act in acts:
        shared_datasets[act] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name=act, img_prefix=img_prefix, model=config['model_dict'][act], vararg_config=config['vararg_config'])
    # Create shared trajectory dataset using manager
    trajectory_dataset = ThreadSafeTrajectoryDataset(manager)

    # Replace queue.Queue with multiprocessing.Queue
    sample_queues = {}
    for policy in shared_datasets:
        sample_queues[policy] = mp.Queue()

    # Replace threading.Lock with multiprocessing.Lock
    plan_lock = mp.Lock()
    model_locks = {k: mp.Lock() for k in config['model_dict']}

    plan_server_flags = [manager.Value('b', True) for _ in range(num_plan_servers)]
    train_server_flags = [manager.Value('b', True) for _ in range(len(shared_datasets))]
    rollout_server_flags = [manager.Value('b', True) for _ in range(num_rollout_servers)]

    # Establish a common start time for all servers and the parent
    import time
    common_start_time = time.time()

    plan_servers = []
    for i in range(num_plan_servers):
        plan_servers.append(PlanServer(
            config,
            acts,
            shared_datasets,
            trajectory_dataset,
            recur_hl=recur_hl,
            idx=i,
            separate_hl_param=separate_hl_param,
            plan_lock=plan_lock,
            model_locks=model_locks,
            model_save_path=trial_path + "/weights",
            running_flag=plan_server_flags[i],
            time_before_train=time_before_train,
            time_before_rollout=time_before_rollout,
            time_before_feedback=time_before_feedback,
            total_run_time=total_run_time,
            start_time=common_start_time
        ))

    # Move models to GPU if available and enabled in config
    # use_cuda = config.get('use_cuda_if_avail', True)
    # device = torch.device("cuda" if use_cuda else "cpu")
    # print(f"Using device: {device}")
    # for policy, model in config['model_dict'].items():
    #     print(f"Moving model for policy {policy} to device {device}")
    #     model.to(device)

    # Create model training servers
    model_training_servers = []
    for i, policy in enumerate(shared_datasets):
        device_id = 0 if is_recurrent_model(config['model_dict'][policy]) else ((i % (num_gpus-1)) + 1 if (isinstance(num_gpus, int) and num_gpus >= 2) else None)
        print("Initializing model training server for policy: ", policy, " on device: ", device_id)
        model_training_server = TrainServer(
            config['model_dict'][policy],
            shared_datasets[policy],
            policy,
            model_save_path=trial_path + "/weights",
            project_name=trial_name,
            model_lock=model_locks[policy],
            running_flag=train_server_flags[i],
            manager=manager,
            num_gpus=num_gpus,
            time_before_train=time_before_train,
            time_before_rollout=time_before_rollout,
            time_before_feedback=time_before_feedback,
            total_run_time=total_run_time,
            device_id=device_id,
            start_time=common_start_time,
            num_acts=len(acts)
        )
        model_training_servers.append(model_training_server)

    rollout_servers = []
    for i in range(num_rollout_servers):
        device_id = (i % num_gpus) if (isinstance(num_gpus, int) and num_gpus >= 2) else None
        print("Initializing rollout server for index: ", i, " on device: ", device_id)
        rollout_servers.append(RolloutServer(
            config,
            model_save_path=trial_path + "/weights",
            acts=acts,
            shared_datasets=shared_datasets,
            rollout_interval=5,
            trajectory_dataset=trajectory_dataset,
            recur_hl=recur_hl,
            idx=i,
            model_locks=model_locks,
            separate_hl_param=separate_hl_param,
            running_flag=rollout_server_flags[i],
            time_before_train=time_before_train,
            time_before_rollout=time_before_rollout,
            time_before_feedback=time_before_feedback,
            total_run_time=total_run_time,
            device_id=device_id,
            start_time=common_start_time
        ))

    # --- Use multiprocessing.Process instead of threading.Thread ---
    data_processes = []
    for plan_server in plan_servers:
        data_process = mp.Process(target=plan_server.run)
        data_processes.append(data_process)
        data_process.start()

    # Create but don't start training processes yet
    training_processes = []
    for model_training_server in model_training_servers:
        training_process = mp.Process(target=model_training_server.run)
        training_processes.append(training_process)

    # Create but don't start rollout processes yet
    rollout_processes = []
    for rollout_server in rollout_servers:
        rollout_process = mp.Process(target=rollout_server.run)
        rollout_processes.append(rollout_process)

    # Run for the specified time
    start_time = common_start_time

    try:
        # First phase: Only planning (no training or rollouts)
        print(f"Starting planning phase for {time_before_train/60} minutes...")
        while time.time() - start_time < min(time_before_train, total_run_time):
            remaining = min(time_before_train, total_run_time) - (time.time() - start_time)
            if remaining > 0:
                print(f"Planning phase: {remaining/60:.1f} minutes remaining before training starts")
                time.sleep(min(60, remaining))  # Update every minute or at the end
        if time.time() - start_time < total_run_time:
            print("Starting training phase...")
            # Freeze normalization updates across all datasets at train start
            try:
                for _ds in shared_datasets.values():
                    if hasattr(_ds, 'freeze_normalization') and _ds.freeze_normalization is not None:
                        _ds.freeze_normalization.value = True
            except Exception:
                pass
            for training_process in training_processes:
                training_process.start()
            while time.time() - start_time < min(time_before_rollout, total_run_time):
                remaining = min(time_before_rollout, total_run_time) - (time.time() - start_time)
                # Crash detection: if any training process has crashed, log and continue
                for idx, p in enumerate(training_processes):
                    if p.exitcode is not None and p.exitcode != 0:
                        print(f"Warning: TrainServer[{idx}] crashed with exit code {p.exitcode}")
                if remaining > 0:
                    print(f"Training phase: {remaining/60:.1f} minutes remaining before rollouts start")
                    time.sleep(min(60, remaining))  # Update every minute or at the end
        if time.time() - start_time < total_run_time:
            print("Starting rollout phase...")
            for rollout_process in rollout_processes:
                rollout_process.start()
            while time.time() - start_time < total_run_time:
                remaining = total_run_time - (time.time() - start_time)
                # Crash detection: if any rollout process has crashed, log and continue
                for idx, p in enumerate(rollout_processes):
                    if p.exitcode is not None and p.exitcode != 0:
                        print(f"Warning: RolloutServer[{idx}] crashed with exit code {p.exitcode}")
                # Also monitor plan servers during this phase
                for idx, p in enumerate(data_processes):
                    if p.exitcode is not None and p.exitcode != 0:
                        print(f"Warning: PlanServer[{idx}] crashed with exit code {p.exitcode}")
                if remaining > 0:
                    print(f"Rollout phase: {remaining/60:.1f} minutes remaining")
                    time.sleep(min(60, remaining))  # Update every minute or at the end
    except KeyboardInterrupt:
        print("\nExecution interrupted by user")
    finally:
        print("\nTime limit reached. Stopping servers...")
        for flag in plan_server_flags:
            flag.value = False
        for flag in train_server_flags:
            flag.value = False
        for flag in rollout_server_flags:
            flag.value = False
        for plan_server in plan_servers:
            plan_server.stop()
        for model_training_server in model_training_servers:
            model_training_server.stop()
        for rollout_server in rollout_servers:
            rollout_server.stop()
    # Wait for processes to finish with timeouts and forced termination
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

    for idx, p in enumerate(data_processes):
        _join_with_timeout(p, f"PlanServer[{idx}]")
        if p.exitcode is not None and p.exitcode != 0:
            print(f"PlanServer[{idx}] exited with code {p.exitcode}")
    for idx, p in enumerate(training_processes):
        _join_with_timeout(p, f"TrainServer[{idx}]")
        if p.exitcode is not None and p.exitcode != 0:
            print(f"TrainServer[{idx}] exited with code {p.exitcode}")
    for idx, p in enumerate(rollout_processes):
        _join_with_timeout(p, f"RolloutServer[{idx}]")
        if p.exitcode is not None and p.exitcode != 0:
            print(f"RolloutServer[{idx}] exited with code {p.exitcode}")
    # Free shared memory buffers allocated for datasets now that all processes are done
    try:
        for ds in shared_datasets.values():
            try:
                ds.free_shared_memory()
            except Exception:
                pass
    except Exception:
        pass
    try:
        manager.shutdown()
    except Exception:
        pass

    # Run final rollouts with the trained model
    stats_dicts = []
    for i in range(num_rollouts):
        _, _, _, _, _, stats_dict = rollout_policy_hlrepredict(config, trial_path + "/weights", acts, env, i, animate_path=trial_path + "/GIFs", recur_hl=recur_hl, separate_hl_param=separate_hl_param)
        stats_dicts.append(stats_dict)

    # Save stats_dicts to a JSON file
    with open(os.path.join(trial_path, 'stats_dicts.json'), 'w') as f:
        stats_dicts = [{k: v for k, v in stats_dict.items() 
                                if not k.startswith('earliest_event') and k != 'inputs_for_earliest_fail_event' and k != 'earliest_success_idx' and k != 'hl_actions_history' and k != 'hl_param_history' and k != 'hl_inputs_history' and k != 'hl_selected_objects_history'} for stats_dict in stats_dicts]
        json.dump(stats_dicts, f)

    print('Wrote stats_dicts to ', os.path.join(trial_path, 'stats_dicts.json'))

    # Create training analysis plots
    print("Creating training analysis plots...")
    weights_dir = os.path.join(trial_path, "weights")
    plots_dir = os.path.join(trial_path, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Plot training curves for each policy
    for policy_name in shared_datasets.keys():
        losses_path = os.path.join(weights_dir, f"{policy_name}_training_losses.pkl")
        if os.path.exists(losses_path):
            plot_save_path = os.path.join(plots_dir, f"{policy_name}_training_curves.png")
            plot_training_curves(losses_path, plot_save_path)
    
    print("Training analysis complete.")

def analyze_training_results(trial_path):
    """
    Analyze training results from a completed trial.
    
    Args:
        trial_path: Path to the trial directory
    """
    weights_dir = os.path.join(trial_path, "weights")
    plots_dir = os.path.join(trial_path, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Find all loss files
    import glob
    loss_files = glob.glob(os.path.join(weights_dir, "*_training_losses.pkl"))
    
    if not loss_files:
        print("No training loss files found")
        return
    
    print(f"Found {len(loss_files)} training loss files")
    
    # Create plots for each policy
    for loss_file in loss_files:
        policy_name = os.path.basename(loss_file).replace("_training_losses.pkl", "")
        plot_save_path = os.path.join(plots_dir, f"{policy_name}_training_curves.png")
        plot_training_curves(loss_file, plot_save_path)
    
    # Create summary statistics
    print("\nTraining Summary:")
    for loss_file in loss_files:
        policy_name = os.path.basename(loss_file).replace("_training_losses.pkl", "")
        try:
            import pickle
            with open(loss_file, 'rb') as f:
                losses_data = pickle.load(f)
            
            training_losses = losses_data.get('training_losses', [])
            validation_losses = losses_data.get('validation_losses', [])
            
            if training_losses:
                final_train_loss = training_losses[-1] if training_losses else "N/A"
                avg_train_loss = sum(training_losses[-100:]) / min(100, len(training_losses)) if training_losses else "N/A"
                final_val_loss = validation_losses[-1] if validation_losses else "N/A"
                avg_val_loss = sum(validation_losses[-100:]) / min(100, len(validation_losses)) if validation_losses else "N/A"
                
                print(f"{policy_name}:")
                print(f"  Final training loss: {final_train_loss:.6f}")
                print(f"  Avg training loss (last 100): {avg_train_loss:.6f}")
                if validation_losses:
                    print(f"  Final validation loss: {final_val_loss:.6f}")
                    print(f"  Avg validation loss (last 100): {avg_val_loss:.6f}")
                print(f"  Total iterations: {len(training_losses)}")
                print()
        except Exception as e:
            print(f"Error analyzing {policy_name}: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run TAMP with optional configuration file')
    parser.add_argument('--config', type=str, help='Path to configuration file', default='opentamp.minimal_tamp.configs.grid_env_config')
    parser.add_argument('--plan_only', action='store_true', help='Only plan, no rollouts')
    parser.add_argument('--symbolic_plan_only', action='store_true', help='Only plan symbolically, no rollouts')
    parser.add_argument('--load_checkpoint', type=str, help='Path to a checkpoint directory to load policy from', default=None)
    parser.add_argument('--analyze', type=str, help='Analyze training results from a trial directory', default=None)
    parser.add_argument('--plot_training_path', type=str, help='Plot training curves from a trial directory', default=None)
    args = parser.parse_args()
    
    if args.analyze:
        analyze_training_results(args.analyze)
    else:
        run_tamp(config_path=args.config, plan_only=args.plan_only, symbolic_plan_only=args.symbolic_plan_only, load_checkpoint=args.load_checkpoint, plot_training_path=args.plot_training_path)
