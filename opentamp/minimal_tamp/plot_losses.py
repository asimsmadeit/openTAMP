import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import argparse
from glob import glob
import json

def smooth_losses(losses, window_size=50):
    """Apply smoothing to the loss values using a moving average."""
    if len(losses) < window_size:
        return losses
    
    smoothed = np.zeros_like(losses, dtype=float)
    for i in range(len(losses)):
        start = max(0, i - window_size // 2)
        end = min(len(losses), i + window_size // 2 + 1)
        smoothed[i] = np.mean(losses[start:end])
    return smoothed

def plot_losses(trial_name, smooth=True, window_size=50, save_fig=True):
    """
    Plot training losses from pickle files in the specified trial directory.
    
    Args:
        trial_name: Name of the trial directory in experiment_logs
        smooth: Whether to apply smoothing to the loss curves
        window_size: Window size for smoothing
        save_fig: Whether to save the figure to a file
    """
    # Construct the path to the trial directory
    base_path = 'experiment_logs'
    
    # Check if the trial_name is a full path or just a name
    if os.path.exists(trial_name) and os.path.isdir(trial_name):
        trial_path = trial_name
    else:
        # If it's just a name, look for it in experiment_logs
        if os.path.exists(os.path.join(base_path, trial_name)):
            trial_path = os.path.join(base_path, trial_name)
        else:
            # Try to find a directory that starts with the trial name
            matching_dirs = glob(os.path.join(base_path, f"{trial_name}_*"))
            if matching_dirs:
                # Sort by modification time (newest last)
                matching_dirs.sort(key=os.path.getmtime)
                trial_path = matching_dirs[-1]  # Use the newest
                print(f"Using latest matching trial: {trial_path}")
            else:
                print(f"Error: Trial directory '{trial_name}' not found in {base_path}")
                return
    
    # Path to the weights directory
    weights_dir = os.path.join(trial_path, 'weights')
    
    if not os.path.exists(weights_dir):
        print(f"Error: Weights directory not found at {weights_dir}")
        return
    
    # Find all pickle files with training losses
    loss_files = glob(os.path.join(weights_dir, '*_training_losses.pkl'))
    
    if not loss_files:
        print(f"No training loss files found in {weights_dir}")
        return
    
    print(f"Found {len(loss_files)} training loss files")
    
    # Create a directory for saving individual plots if needed
    plots_dir = os.path.join(trial_path, 'loss_plots')
    if save_fig and not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    
    # Sort loss files for consistent ordering
    loss_files.sort()
    
    # Create a figure with subplots - one for each loss file
    fig, axes = plt.subplots(len(loss_files), 1, figsize=(12, 5 * len(loss_files)), sharex=True)
    
    # If there's only one file, axes won't be an array
    if len(loss_files) == 1:
        axes = [axes]
    
    # Process each loss file
    for i, loss_file in enumerate(loss_files):
        policy_name = os.path.basename(loss_file).replace('_training_losses.pkl', '')
        
        try:
            with open(loss_file, 'rb') as f:
                losses = pickle.load(f)
            
            if not losses:
                print(f"Warning: No losses found in {loss_file}")
                continue
            
            # Check for negative losses (e.g., from negative log-likelihood)
            has_negative_losses = any(loss < 0 for loss in losses)
            
            # Create x-axis values (iterations)
            iterations = np.arange(len(losses))
            
            # Plot raw losses with low alpha
            axes[i].plot(iterations, losses, alpha=0.3, color='blue', label='Raw')
            
            # Plot smoothed losses if requested
            if smooth and len(losses) > 1:
                smoothed_losses = smooth_losses(losses, window_size)
                axes[i].plot(iterations, smoothed_losses, linewidth=2, color='red', label='Smoothed')
            
            # Set labels and title for this subplot
            axes[i].set_title(f'{policy_name} Training Loss')
            axes[i].set_ylabel('Loss')
            if i == len(loss_files) - 1:  # Only add x-label to bottom plot
                axes[i].set_xlabel('Iteration')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
            
            # Add some statistics to the plot
            mean_loss = np.mean(losses[-min(100, len(losses)):])
            min_loss = np.min(losses)
            max_loss = np.max(losses)
            stats_text = f'Recent Mean: {mean_loss:.4f}\nMin: {min_loss:.4f}'
            if has_negative_losses:
                stats_text += f'\nMax: {max_loss:.4f}'
            axes[i].text(0.02, 0.95, stats_text, 
                         transform=axes[i].transAxes, 
                         bbox=dict(facecolor='white', alpha=0.8))
            
            # Use log scale for y-axis if the losses vary widely
            if has_negative_losses:
                axes[i].set_yscale('symlog', linthresh=0.1)  # Use symlog for negative values
                print(f"Using symlog scale for {policy_name} due to negative loss values")
            elif max(losses) / max(1e-10, min(losses)) > 100:
                axes[i].set_yscale('log')
                print(f"Using logarithmic scale for {policy_name} due to wide range of loss values")
            
            print(f"Processed {policy_name}: {len(losses)} iterations, final loss: {losses[-1]:.4f}")
            
            # Save individual plot if requested
            if save_fig:
                individual_fig = plt.figure(figsize=(10, 6))
                plt.plot(iterations, losses, alpha=0.3, color='blue', label='Raw')
                if smooth and len(losses) > 1:
                    plt.plot(iterations, smoothed_losses, linewidth=2, color='red', label='Smoothed')
                plt.title(f'{policy_name} Training Loss')
                plt.xlabel('Iteration')
                plt.ylabel('Loss')
                plt.grid(True, alpha=0.3)
                plt.legend()
                if has_negative_losses:
                    plt.yscale('symlog', linthresh=0.1)
                elif max(losses) / max(1e-10, min(losses)) > 100:
                    plt.yscale('log')
                plt.tight_layout()
                
                individual_save_path = os.path.join(plots_dir, f'{policy_name}_loss.png')
                plt.savefig(individual_save_path, dpi=150)
                plt.close(individual_fig)
                print(f"Individual plot saved to {individual_save_path}")
            
        except Exception as e:
            print(f"Error processing {loss_file}: {e}")
            axes[i].text(0.5, 0.5, f"Error: {str(e)}", 
                         ha='center', va='center', transform=axes[i].transAxes)
    
    # Add an overall title
    fig.suptitle(f'Training Losses for {os.path.basename(trial_path)}', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.97])  # Adjust for the suptitle
    
    # Save the combined figure if requested
    if save_fig:
        save_path = os.path.join(trial_path, 'training_losses.png')
        plt.savefig(save_path, dpi=150)
        print(f"Combined plot saved to {save_path}")
    
    # Show the plot
    plt.show()

## TODO: should consume a list of metrics to plot, and submodule them all in one jpeg
def plot_metrics(trial_name):
    """
    Plot custom metrics (e.g., success rate) from JSON files in the stats subdirectory of a trial.

    This function:
    1. Enumerates all JSON files in the trial's 'stats' subdirectory.
    2. Loads each JSON and extracts 'success rate' and 'timestamp' metrics from lists of dicts.
    3. Plots success rate vs. standardized timestamp (relative to the first timestamp found), with a smoothing line.

    Args:
        trial_name: Name of the trial directory in experiment_logs or a full path.
    """
    # Construct the path to the trial directory
    base_path = 'experiment_logs'
    if os.path.exists(trial_name) and os.path.isdir(trial_name):
        trial_path = trial_name
    else:
        if os.path.exists(os.path.join(base_path, trial_name)):
            trial_path = os.path.join(base_path, trial_name)
        else:
            from glob import glob
            matching_dirs = glob(os.path.join(base_path, f"{trial_name}_*"))
            if matching_dirs:
                matching_dirs.sort(key=os.path.getmtime)
                trial_path = matching_dirs[-1]
                print(f"Using latest matching trial: {trial_path}")
            else:
                print(f"Error: Trial directory '{trial_name}' not found in {base_path}")
                return

    stats_dir = os.path.join(trial_path, 'stats')
    if not os.path.exists(stats_dir):
        print(f"Error: Stats directory not found at {stats_dir}")
        return

    # Find all JSON files in the stats directory
    json_files = [os.path.join(stats_dir, f) for f in os.listdir(stats_dir) if f.endswith('.json')]
    if not json_files:
        print(f"No JSON stats files found in {stats_dir}")
        return

    # Load all metrics
    all_timestamps = []
    all_success_rates = []
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            # If the file contains a list, iterate through it
            if isinstance(data, list):
                for entry in data:
                    # Accept "is_success" as the metric (boolean)
                    if "is_success" in entry:
                        success_rate = float(entry["is_success"])
                    else:
                        continue

                    # Accept "timestamp" as the time key
                    if "timestamp" in entry:
                        timestamp = entry["timestamp"]
                    elif "timestep" in entry:
                        timestamp = entry["timestep"]
                    elif "time" in entry:
                        timestamp = entry["time"]
                    else:
                        continue

                    all_timestamps.append(timestamp)
                    all_success_rates.append(success_rate)
            elif isinstance(data, dict):
                # Fallback: handle single dict as before
                if "is_success" in data:
                    success_rate = float(data["is_success"])
                else:
                    continue

                if "timestamp" in data:
                    timestamp = data["timestamp"]
                elif "timestep" in data:
                    timestamp = data["timestep"]
                elif "time" in data:
                    timestamp = data["time"]
                else:
                    continue

                all_timestamps.append(timestamp)
                all_success_rates.append(success_rate)
        except Exception as e:
            print(f"Error reading {json_file}: {e}")

    if not all_timestamps:
        print("No valid metrics found.")
        return

    # Standardize timestamps to start at zero
    min_timestamp = min(all_timestamps)
    standardized_timestamps = [t - min_timestamp for t in all_timestamps]

    # Sort by timestamp for plotting
    sorted_pairs = sorted(zip(standardized_timestamps, all_success_rates))
    standardized_timestamps, all_success_rates = zip(*sorted_pairs)

    # Plot
    plt.figure(figsize=(10, 6))
    def smooth_curve(y, window_size=25):
        if len(y) < window_size:
            return y
        y = np.array(y)
        smoothed = np.zeros_like(y, dtype=float)
        for i in range(len(y)):
            start = max(0, i - window_size // 2)
            end = min(len(y), i + window_size // 2 + 1)
            smoothed[i] = np.mean(y[start:end])
        return smoothed

    smoothed_success = smooth_curve(all_success_rates, window_size=25)
    plt.plot(standardized_timestamps, smoothed_success, color='red', linewidth=2, label='Smoothed')

    plt.xlabel('Time since start of rollouts (seconds)')
    plt.ylabel('Success Rate')
    plt.title(f'Success Rate vs. Time for {os.path.basename(trial_path)}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.legend()

    # Save the plot
    save_path = os.path.join(trial_path, 'success_rate_vs_time.png')
    plt.savefig(save_path, dpi=150)
    print(f"Success rate plot saved to {save_path}")

    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot training losses from a trial')
    parser.add_argument('trial_name', type=str, help='Name or path of the trial directory')
    parser.add_argument('--no_smooth', action='store_true', help='Disable smoothing of loss curves')
    parser.add_argument('--window_size', type=int, default=50, help='Window size for smoothing')
    parser.add_argument('--no_save', action='store_true', help='Do not save the figure')
    
    args = parser.parse_args()
    
    plot_losses(
        trial_name=args.trial_name,
        smooth=not args.no_smooth,
        window_size=args.window_size,
        save_fig=not args.no_save
    ) 

    plot_metrics(
        trial_name=args.trial_name
    )