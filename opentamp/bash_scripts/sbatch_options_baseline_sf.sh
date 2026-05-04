#!/bin/bash
#
# Logical Options Framework — submit Phase 1 (option array) then Phase 2 (dependency).
#
# Run on the LOGIN / submit host (do NOT sbatch this file):
#   cd /path/to/openTAMP
#   bash opentamp/bash_scripts/sbatch_options_baseline_sf.sh
#
# Override defaults:
#   TRIAL_NAME=my_run SAVE_DIR=my_dir bash sbatch_options_baseline_sf.sh
#
set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "ERROR: This file is a login-node submit helper, not a batch job."
  echo "From the openTAMP repo root run:"
  echo "  bash opentamp/bash_scripts/sbatch_options_baseline.sh"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Stamp once here so Phase 1 and Phase 2 share the same base trial name.
# _find_most_recent_option_dir in Phase 2 searches by trial name prefix,
# so they must match.
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SHARED_TRIAL_NAME="${TRIAL_NAME:-lof_baseline}_${TIMESTAMP}"
SHARED_SAVE_DIR="${SAVE_DIR:-saved_baselines}"

echo "Trial name: ${SHARED_TRIAL_NAME}"
echo "Save dir:   ${SHARED_SAVE_DIR}"

ARRAY_JOB="$(sbatch --parsable \
    --export=ALL,TRIAL_NAME="${SHARED_TRIAL_NAME}",SAVE_DIR="${SHARED_SAVE_DIR}" \
    "$SCRIPT_DIR/run_lof_option_sf.sh")"
echo "Submitted option array job: ${ARRAY_JOB}"

DEP_JOB="$(sbatch --parsable \
    --dependency=afterok:"${ARRAY_JOB}" \
    --export=ALL,TRIAL_NAME="${SHARED_TRIAL_NAME}",SAVE_DIR="${SHARED_SAVE_DIR}" \
    "$SCRIPT_DIR/run_lof_highlevel_sf.sh")"
echo "High-level job queued: ${DEP_JOB} (afterok ${ARRAY_JOB})"