#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH -a 0-2
#SBATCH --nodes=1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH -o logs/lof_option_%A_%a.out
#SBATCH -e logs/lof_option_%A_%a.err

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# openTAMP repo root (parent of opentamp/)
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

mkdir -p logs
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PATH="${REPO_ROOT}/.venv/bin:${PATH:-}"

python -m opentamp.baselines.options_baseline \
    --trial_name "lof_baseline" \
    --save_dir "saved_baselines" \
    --phase 1 \
    --option_id "$SLURM_ARRAY_TASK_ID" \
    --num_envs 32 \
    --num_timesteps 5000000 \
    --wall_penalty 0.5
