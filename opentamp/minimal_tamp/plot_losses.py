import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import argparse
from glob import glob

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
            axes[i].text(0.02, 0.95, f'Recent Mean: {mean_loss:.4f}\nMin: {min_loss:.4f}', 
                         transform=axes[i].transAxes, 
                         bbox=dict(facecolor='white', alpha=0.8))
            
            # Use log scale for y-axis if the losses vary widely
            if max(losses) / max(1e-10, min(losses)) > 100:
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
                if max(losses) / max(1e-10, min(losses)) > 100:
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