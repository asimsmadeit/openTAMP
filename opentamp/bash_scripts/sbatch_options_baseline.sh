#!/bin/bash
#
# Logical Options Framework — submit Phase 1 (option array) then Phase 2 (dependency).
#
# Run on the LOGIN / submit host with bash (same idea as manually chaining sbatch):
#   cd /path/to/openTAMP
#   bash opentamp/bash_scripts/sbatch_options_baseline.sh
#
# Do NOT: sbatch this file. Slurm stages only this script on the compute node, so
# sibling run_lof_*.sh paths break (see opentamp/bash_scripts/sbatch_rppo_baseline.sh
# for a single-job pattern that *is* meant to be sbatch'd).
#
set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "ERROR: This file is a login-node submit helper, not a batch job."
  echo "From the openTAMP repo root run:"
  echo "  bash opentamp/bash_scripts/sbatch_options_baseline.sh"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARRAY_JOB="$(sbatch --parsable "$SCRIPT_DIR/run_lof_option.sh")"
echo "Submitted option array job: $ARRAY_JOB"

DEP_JOB="$(sbatch --parsable --dependency=afterok:"$ARRAY_JOB" "$SCRIPT_DIR/run_lof_highlevel.sh")"
echo "High-level job queued: $DEP_JOB (afterok $ARRAY_JOB)"
