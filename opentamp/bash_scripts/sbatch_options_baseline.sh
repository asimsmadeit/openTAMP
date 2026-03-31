#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARRAY_JOB=$(sbatch --parsable "$SCRIPT_DIR/run_lof_option.sh")
echo "Submitted option array job: $ARRAY_JOB"

sbatch --dependency=afterok:"$ARRAY_JOB" "$SCRIPT_DIR/run_lof_highlevel.sh"
echo "High-level job queued."
