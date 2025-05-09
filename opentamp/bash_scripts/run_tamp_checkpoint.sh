#!/bin/bash
# Run TAMP with a pre-trained policy
python -m opentamp.minimal_tamp.main \
    --config opentamp.minimal_tamp.configs.grid_env_config \
    --load_checkpoint sample_grid_0 