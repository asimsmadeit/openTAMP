#!/bin/bash
#
# Submit Phase 1 (LL options array) then Phase 2 (HL, dependency) to Slurm.
#
# Run from the openTAMP repo root (NOT via sbatch):
#   bash opentamp/bash_scripts/sbatch_sf_options.sh
#
# Override trial name:
#   TRIAL_NAME=my_run bash opentamp/bash_scripts/sbatch_sf_options.sh

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "ERROR: This is a login-node submit helper, not a batch job."
  echo "Run: bash opentamp/bash_scripts/sbatch_sf_options.sh"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Shared trial name so Phase 2 can find Phase 1 checkpoints
export TRIAL_NAME="${TRIAL_NAME:-sf_options_$(date +%Y%m%d_%H%M%S)}"
export TRAIN_DIR="${TRAIN_DIR:-./train_dir_sf_options}"

echo "Trial: ${TRIAL_NAME}"
echo "Train dir: ${TRAIN_DIR}"

# Phase 1: option array (0, 1, 2)
ARRAY_JOB="$(sbatch --parsable --export=ALL "$SCRIPT_DIR/run_sf_option.sh")"
echo "Submitted Phase 1 option array: ${ARRAY_JOB}"

# Phase 2: HL (depends on all Phase 1 completing)
HL_JOB="$(sbatch --parsable --dependency=afterok:"${ARRAY_JOB}" --export=ALL "$SCRIPT_DIR/run_sf_highlevel.sh")"
echo "Queued Phase 2 HL: ${HL_JOB} (afterok ${ARRAY_JOB})"
