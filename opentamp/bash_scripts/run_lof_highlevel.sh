#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -G l40s:2
#SBATCH --time=05:30:00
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

TRIAL_NAME=$1
SAVE_DIR=$2

python baselines/options_baseline.py \
    --trial_name $TRIAL_NAME \
    --save_dir $SAVE_DIR \
    --phase 2 \
    --num_envs 32 \
    --num_timesteps 5000000 \
    --max_option_steps 100 \
    --hl_step_penalty 0.01 \
    --wall_penalty 0.5