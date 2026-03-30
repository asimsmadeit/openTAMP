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
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

mkdir -p logs
export PYTHONPATH="$ROOT:$PYTHONPATH"
export PATH="$ROOT/.venv/bin:$PATH"

python baselines/options_baseline.py \
    --trial_name "lof_baseline" \
    --save_dir "saved_baselines" \
    --phase 2 \
    --num_envs 32 \
    --num_timesteps 50000000 \
    --max_option_steps 100 \
    --hl_step_penalty 0.01 \
    --wall_penalty 0.5