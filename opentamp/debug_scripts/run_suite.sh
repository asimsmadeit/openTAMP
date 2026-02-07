#!/bin/bash

# For speed on Engaging clusters
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1


python -m opentamp.minimal_tamp.main --suite grid_suite
