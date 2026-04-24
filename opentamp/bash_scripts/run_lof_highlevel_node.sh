#!/bin/bash
#SBATCH -p mit_normal_gpu          # <-- non-preemptable GPU partition
#SBATCH --nodes=1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=6:00:00             # <-- mit_normal_gpu hard limit is 6 hours
#SBATCH --output=logs/lof_highlevel_%j.out
#SBATCH --error=logs/lof_highlevel_%j.err

# Note: removed --requeue since jobs on mit_normal_gpu are not preempted

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

mkdir -p logs
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export PATH="${ROOT}/.venv/bin:${PATH:-}"

PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python"
fi

"$PY" -m opentamp.baselines.options_baseline \
    --trial_name "lof_baseline" \
    --save_dir "saved_baselines" \
    --phase 2 \
    --num_envs 8 \
    --num_timesteps 500000 \
    --max_option_steps 100 \
    --hl_step_penalty 0.01 \
    --wall_penalty 0.5