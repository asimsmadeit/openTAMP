#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH -a 0-2
#SBATCH --nodes=1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH -o logs/lof_option_%A_%a.out
#SBATCH -e logs/lof_option_%A_%a.err

# Submit from openTAMP repo root.
# SLURM_ARRAY_TASK_ID 0/1/2 selects which option to train.
# Override trial name or save dir at submission time:
#   sbatch --export=ALL,TRIAL_NAME=my_run,SAVE_DIR=my_dir run_lof_option.sh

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

# TRIAL_NAME: if passed in from the orchestrator it already contains a
# timestamp; if running standalone, append one now.
if [[ -z "${TRIAL_NAME:-}" ]]; then
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  TRIAL_NAME="lof_baseline_${TIMESTAMP}"
fi
SAVE_DIR="${SAVE_DIR:-saved_baselines}"

mkdir -p "${SAVE_DIR}"

echo "=== Slurm job info ==="
echo "Job ID:    ${SLURM_JOB_ID:-<none>}"
echo "Array ID:  ${SLURM_ARRAY_TASK_ID:-<none>}"
echo "Node:      $(hostname)"
echo "CPUs:      ${SLURM_CPUS_PER_TASK:-?}"
echo "GPUs:      ${CUDA_VISIBLE_DEVICES:-?}"
echo "Trial:     ${TRIAL_NAME}"
echo "Save dir:  ${SAVE_DIR}"
nvidia-smi -L 2>/dev/null || true
echo "======================"

"$PY" -m opentamp.baselines.samplefactory_options \
    --phase 1 \
    --option_id "${SLURM_ARRAY_TASK_ID}" \
    --experiment "${TRIAL_NAME}_option${SLURM_ARRAY_TASK_ID}" \
    --train_dir "${SAVE_DIR}" \
    --num_workers 16 \
    --num_envs_per_worker 2 \
    --train_for_env_steps 20000000 \
    --obs_scale 255.0