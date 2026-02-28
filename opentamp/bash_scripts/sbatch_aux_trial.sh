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
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

# mkdir -p logs
source "$ROOT/.venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$ROOT:$PYTHONPATH"

python -m opentamp.baselines.rppo_baseline \
    --trial_name aux_pct_explored_10M \
    --env opentamp.envs.experimental_floorplan_env.FloorplanEnvWrapper \
    --num_envs 32 \
    --num_timesteps 10000000 \
    --num_episodes 20 \
    --aux \
    --aux_coef 0.1 \
    --save_dir saved_baselines
