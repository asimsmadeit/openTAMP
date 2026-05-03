#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=logs/lof_highlevel_%j.out
#SBATCH --error=logs/lof_highlevel_%j.err

# Phase 2: HL training. Queue via:
#   sbatch --dependency=afterok:<array_job_id> opentamp/bash_scripts/run_lof_highlevel.sh
# or use sbatch_options_baseline.sh to chain LL+HL automatically.
# Override trial name or save dir at submission time:
#   sbatch --export=ALL,TRIAL_NAME=my_run,SAVE_DIR=my_dir run_lof_highlevel.sh

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

module load miniforge
conda activate openPlanPoetry
PY="$(which python)"

export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p logs
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

# TRIAL_NAME must match the one used in Phase 1 so _find_most_recent_option_dir
# can locate the saved option models. When submitted via the orchestrator,
# TRIAL_NAME is already set and timestamped. When run standalone, append now.
if [[ -z "${TRIAL_NAME:-}" ]]; then
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  TRIAL_NAME="lof_baseline_${TIMESTAMP}"
fi
SAVE_DIR="${SAVE_DIR:-saved_baselines}"

mkdir -p "${SAVE_DIR}"

echo "=== Slurm job info ==="
echo "Job ID:    ${SLURM_JOB_ID:-<none>}"
echo "Node:      $(hostname)"
echo "CPUs:      ${SLURM_CPUS_PER_TASK:-?}"
echo "GPUs:      ${CUDA_VISIBLE_DEVICES:-?}"
echo "Trial:     ${TRIAL_NAME}"
echo "Save dir:  ${SAVE_DIR}"
nvidia-smi -L 2>/dev/null || true
echo "======================"

# Option model dirs must match the experiment names used in Phase 1.
OPT0_DIR="${SAVE_DIR}/${TRIAL_NAME}_option0"
OPT1_DIR="${SAVE_DIR}/${TRIAL_NAME}_option1"
OPT2_DIR="${SAVE_DIR}/${TRIAL_NAME}_option2"

"$PY" -m opentamp.baselines.samplefactory_options \
    --phase 2 \
    --experiment "${TRIAL_NAME}_highlevel" \
    --train_dir "${SAVE_DIR}" \
    --option_0_model_dir "${OPT0_DIR}" \
    --option_1_model_dir "${OPT1_DIR}" \
    --option_2_model_dir "${OPT2_DIR}" \
    --num_workers 8 \
    --num_envs_per_worker 2 \
    --train_for_env_steps 100000000 \
    --obs_scale 255.0