import os
import json
import glob
import pandas as pd
from typing import List, Dict, Any, Optional
import matplotlib.pyplot as plt

class Study:
    """Class to analyze a collection of experiment trials."""
    
    def __init__(self, study_pattern: str):
        """
        Initialize study by loading trials matching the pattern.
        
        Args:
            study_pattern: Glob pattern for trial directories.
                           e.g. "experiment_logs/my_study_*"
        """
        self.trials = self._load_trials(study_pattern)
        print(f"Loaded {len(self.trials)} trials.")

    def _load_trials(self, pattern: str) -> List[Dict[str, Any]]:
        trials = []
        paths = glob.glob(pattern)
        
        for path in paths:
            if not os.path.isdir(path):
                continue
                
            trial_data = {"path": path, "name": os.path.basename(path)}
            
            # Load Config
            config_path = os.path.join(path, "config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    trial_data["config"] = json.load(f)
            
            # Load Stats (Support both Planning and Rollout)
            plan_stats_path = os.path.join(path, "planning_stats.json")
            if os.path.exists(plan_stats_path):
                with open(plan_stats_path, 'r') as f:
                    trial_data["planning_stats"] = json.load(f)
                    
            rollout_stats_path = os.path.join(path, "stats_dicts.json")
            if os.path.exists(rollout_stats_path):
                with open(rollout_stats_path, 'r') as f:
                    trial_data["rollout_stats"] = json.load(f)
            
            trials.append(trial_data)
        
        return trials

    def get_summary_df(self) -> pd.DataFrame:
        """Return a DataFrame summarizing the trials."""
        rows = []
        for t in self.trials:
            row = {"name": t["name"]}
            
            # Flatten config params of interest (naive flattening)
            if "config" in t:
                # Add top level
                for k, v in t["config"].items():
                    if not isinstance(v, dict):
                        row[f"cfg_{k}"] = v
                # Add training/planning subconfigs
                if "training" in t["config"]:
                    for k, v in t["config"]["training"].items():
                         if not isinstance(v, dict):
                            row[f"train_{k}"] = v
            
            # Add stats
            if "planning_stats" in t:
                for k, v in t["planning_stats"].items():
                    row[f"stat_{k}"] = v
            
            rows.append(row)
            
        return pd.DataFrame(rows)
    
    def plot_metric(self, metric_name: str, x_axis: str = None):
        """Simple plotting helper."""
        df = self.get_summary_df()
        stat_col = f"stat_{metric_name}"
        if stat_col not in df.columns:
            print(f"Metric {metric_name} not found in summary.")
            return
            
        if x_axis:
            # Sort by x_axis
            df = df.sort_values(x_axis)
            plt.plot(df[x_axis], df[stat_col], 'o-')
            plt.xlabel(x_axis)
        else:
            df[stat_col].plot(kind='bar')
            plt.xticks(range(len(df)), df["name"], rotation=45)
            
        plt.ylabel(metric_name)
        plt.title(f"Study Analysis: {metric_name}")
        plt.tight_layout()
        print("Plot created.")
