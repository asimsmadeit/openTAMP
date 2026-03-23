#!/bin/bash
set -e

ARRAY_JOB=$(sbatch --parsable bash_scripts/run_lof_option.sh)
echo "Submitted option array job: $ARRAY_JOB"

sbatch --dependency=afterok:$ARRAY_JOB bash_scripts/run_lof_highlevel.sh
echo "High-level job queued."