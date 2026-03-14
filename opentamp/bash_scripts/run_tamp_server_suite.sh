export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1


poetry run python -m opentamp.minimal_tamp.main \
	    --suite nav_2d_imitation_128_suite > curr_job_output.txt

