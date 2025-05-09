# OpenTAMP Experiment Workflow

This document describes the process for launching, monitoring, and retrieving results from experiments using the OpenTAMP framework.

---

## 1. Preparing and Launching Jobs

### a. Push Your Changes

Before running any experiments on the server, make sure your code is up to date and pushed to GitHub:

```bash
git add .
git commit -m "Describe your changes"
git push
```

### b. Connect to the Server

You must be connected to the server via VPN. Use the provided script:

```bash
./vpn_connect
```

This will establish a secure connection to the compute server.

### c. Launching an Experiment

SSH into the server and navigate to your OpenTAMP directory. Then, launch your experiment using the appropriate bash script, for example:

```bash
bash opentamp/bash_scripts/run_tamp.sh
```

Or, to run a rollout from a checkpoint:

```bash
bash opentamp/bash_scripts/run_tamp_checkpoint.sh
```

You can also run jobs directly with:

```bash
python -m opentamp.minimal_tamp.main --config opentamp.minimal_tamp.configs.grid_env_config
```

---

## 2. Retrieving Results

After your experiment has finished, you can pull the results back to your local machine using the provided fetch script:

```bash
./server_fetch {server_idx} {trial_name_on_server}
```

- `{server_idx}`: The index or identifier for the server you ran the job on.
- `{trial_name_on_server}`: The name of the trial directory as it appears on the server (e.g., `sample_grid_0`).

**Note:**  
When you pull results, the script will add a `server_` prefix to the job name in your local directory. For example, if your trial was `sample_grid_0` on the server, it will appear as `server_sample_grid_0` locally.

---

## 3. Analyzing Results

### a. Plotting Losses

You can visualize training losses using the provided plotting script:

```bash
python -m opentamp.minimal_tamp.plot_losses --trial_dir path/to/server_sample_grid_0
```

#### API for `plot_losses.py`

- **Input:**  
  The script expects a directory containing training loss files, typically named like `hl_training_losses.pkl`, `hl_param_training_losses.pkl`, etc., inside the `weights` subdirectory of your trial directory.

- **Usage Example:**
  ```bash
  python -m opentamp.minimal_tamp.plot_losses server_sample_grid_0
  ```

- **What it does:**  
  The script will load the loss files and plot the training loss curves for each policy (e.g., high-level, parameter, and low-level policies).

### b. Analysing Rollout Statistics

> **🚨 TODO: ANALYZE ROLLOUT STATISTICS! 🚨**
>
> ---
>
> 📝 **Don't forget to fill in this section!**
>
> - Add **clear instructions** and **examples** for analyzing rollout statistics (e.g., success rates, episode stats, etc.) after experiments.
> - Specify **where to find rollout results** (file locations, formats).
> - Explain **how to interpret the results** (what do the numbers mean?).
> - List or link to any **scripts/tools** for further analysis (e.g., plotting, summary scripts).
>
> **Example content to add:**
> - _"Rollout results are saved in `server_sample_grid_0/rollout_stats.pkl`. You can load them with `load_pkl.py` and inspect fields like `success_rate`, `mean_reward`, etc."_
> - _"To plot rollout success rates, run: `python scripts/plot_rollout_stats.py server_sample_grid_0/rollout_stats.pkl`"_
>
> ---
>
> **MAKE THIS SECTION AWESOME BEFORE SHARING!**

---

## 4. Additional Notes

- Always ensure your code is pushed to GitHub before launching jobs on the server.
- The server will run the latest code from the repository at the time you launch the job.
- If you need to produce GIFs from a checkpoint, use the `--load_checkpoint` argument as described in the main README and bash scripts.
- For troubleshooting or inspecting data, you can use the `load_pkl.py` script to interactively explore pickle files.

---

Happy experimenting! 