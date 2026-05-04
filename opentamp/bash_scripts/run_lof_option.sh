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

# Submit from openTAMP repo root (same as opentamp/bash_scripts/sbatch_rppo_baseline.sh).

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
    --phase 1 \
    --option_id "$SLURM_ARRAY_TASK_ID" \
    --num_envs 16 \
    --num_timesteps 20000000 \
    --wall_penalty 0.5
