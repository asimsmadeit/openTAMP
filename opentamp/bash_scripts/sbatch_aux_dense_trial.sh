#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=05:30:00
#SBATCH --output=logs/aux_dense_trial_%j.out
#SBATCH --error=logs/aux_dense_trial_%j.err

# Auxiliary PPO with dense reward targets (rel_pos_to_waypoint, rel_pos_to_door).
# Uses Nav2DAuxEnvWrapperWaypoint (waypoint reward) and DENSE_AUX_TARGET_DIMS.

set -e
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

# Headless: no display on compute nodes
export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

# mkdir -p logs
export PYTHONPATH="$ROOT:$PYTHONPATH"

# Use venv python directly (activation can fail under sbatch/conda)
"$ROOT/.venv/bin/python" -m opentamp.baselines.rppo_baseline \
    --trial_name aux_dense_waypoint_10M \
    --env opentamp.envs.nav_2d_aux_env.Nav2DAuxEnvWrapperWaypoint \
    --num_envs 32 \
    --num_timesteps 10000000 \
    --checkpoint_interval 9999999 \
    --num_episodes 20 \
    --pixel_feat \
    --aux_dense \
    --aux_coef 0.01 \
    --success_checkpoint 2.0 \
    --save_dir saved_baselines
