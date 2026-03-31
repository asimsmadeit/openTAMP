#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --nodes=1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/lof_highlevel_%j.out
#SBATCH --error=logs/lof_highlevel_%j.err

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
    --phase 2 \
    --num_envs 32 \
    --num_timesteps 50000000 \
    --max_option_steps 100 \
    --hl_step_penalty 0.01 \
    --wall_penalty 0.5
