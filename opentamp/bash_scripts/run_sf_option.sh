#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH -a 0-2
#SBATCH --nodes=1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH -o logs/sf_option_%A_%a.out
#SBATCH -e logs/sf_option_%A_%a.err

# Phase 1: Train LL option policies with Sample Factory.
# SLURM_ARRAY_TASK_ID 0/1/2 selects which option.
#
# Submit from openTAMP repo root:
#   sbatch opentamp/bash_scripts/run_sf_option.sh
#
# Override:
#   sbatch --export=ALL,TRIAL_NAME=my_run run_sf_option.sh

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p logs
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python"
fi

# Domain: 3-6 room procedural, unseen target, wall avoidance
NAV2D_ENV="${NAV2D_ENV_CLASS:-opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch}"

if [[ -z "${TRIAL_NAME:-}" ]]; then
  TRIAL_NAME="sf_options_$(date +%Y%m%d_%H%M%S)"
fi
TRAIN_DIR="${TRAIN_DIR:-./train_dir_sf_options}"

echo "=== Phase 1: Option ${SLURM_ARRAY_TASK_ID} ==="
echo "Job: ${SLURM_JOB_ID:-local}  Node: $(hostname)"
echo "Trial: ${TRIAL_NAME}  Env: ${NAV2D_ENV}"
nvidia-smi -L 2>/dev/null || true

"$PY" -m opentamp.baselines.sf_options_baseline \
    --phase 1 \
    --option_id "${SLURM_ARRAY_TASK_ID}" \
    --experiment "${TRIAL_NAME}_option${SLURM_ARRAY_TASK_ID}" \
    --train_dir "${TRAIN_DIR}" \
    --nav2d_env_class "${NAV2D_ENV}" \
    --num_workers 16 \
    --num_envs_per_worker 2 \
    --train_for_env_steps 20000000 \
    --obs_scale 255.0
