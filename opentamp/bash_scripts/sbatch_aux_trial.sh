#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=05:30:00
#SBATCH --output=logs/aux_trial_%j.out
#SBATCH --error=logs/aux_trial_%j.err

# Adjust for your cluster: --partition=, --account=, etc.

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
    --trial_name aux_pct_explored_10M \
    --env opentamp.envs.nav_2d_aux_env.Nav2DAuxEnvWrapper \
    --num_envs 32 \
    --num_timesteps 10000000 \
    --checkpoint_interval 9999999 \
    --num_episodes 20 \
    --aux \
    --aux_coef 0.01 \
    --success_checkpoint 2.0 \
    --save_dir saved_baselines
