#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH -o logs/sf_highlevel_%j.out
#SBATCH -e logs/sf_highlevel_%j.err

# Phase 2: Train HL policy with frozen LL options (Sample Factory, LSTM).
#
# Submit after Phase 1 completes:
#   sbatch --dependency=afterok:<array_job_id> opentamp/bash_scripts/run_sf_highlevel.sh
#
# Or use sbatch_sf_options.sh to chain both phases.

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

NAV2D_ENV="${NAV2D_ENV_CLASS:-opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch}"

if [[ -z "${TRIAL_NAME:-}" ]]; then
  echo "ERROR: TRIAL_NAME must be set (must match Phase 1 to find option checkpoints)."
  exit 1
fi
TRAIN_DIR="${TRAIN_DIR:-./train_dir_sf_options}"

# Locate frozen LL option model dirs from Phase 1
OPT0_DIR="${TRAIN_DIR}/${TRIAL_NAME}_option0"
OPT1_DIR="${TRAIN_DIR}/${TRIAL_NAME}_option1"
OPT2_DIR="${TRAIN_DIR}/${TRIAL_NAME}_option2"

for d in "$OPT0_DIR" "$OPT1_DIR" "$OPT2_DIR"; do
  if [[ ! -d "$d" ]]; then
    echo "ERROR: Option model dir not found: $d"
    echo "Run Phase 1 first with the same TRIAL_NAME."
    exit 1
  fi
done

echo "=== Phase 2: High-Level Policy ==="
echo "Job: ${SLURM_JOB_ID:-local}  Node: $(hostname)"
echo "Trial: ${TRIAL_NAME}  Env: ${NAV2D_ENV}"
echo "Opt0: ${OPT0_DIR}"
echo "Opt1: ${OPT1_DIR}"
echo "Opt2: ${OPT2_DIR}"
nvidia-smi -L 2>/dev/null || true

"$PY" -m opentamp.baselines.sf_options_baseline \
    --phase 2 \
    --experiment "${TRIAL_NAME}_highlevel" \
    --train_dir "${TRAIN_DIR}" \
    --nav2d_env_class "${NAV2D_ENV}" \
    --option_0_model_dir "${OPT0_DIR}" \
    --option_1_model_dir "${OPT1_DIR}" \
    --option_2_model_dir "${OPT2_DIR}" \
    --num_workers 8 \
    --num_envs_per_worker 2 \
    --train_for_env_steps 100000000 \
    --obs_scale 255.0
