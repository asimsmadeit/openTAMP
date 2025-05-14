#
#   Utility to build .csv tables for experiment results
#

from stable_baselines3.common.utils import get_device
from sb3_contrib import RecurrentPPO 
from tbparse import SummaryReader
import pandas as pd

model = RecurrentPPO.load("saved_model", device=get_device("auto"))
print(model.get_parameters())  # weights
print(model.get_env())  # environment info

print(model.policy)  

hyperparams = {
    "algorithm": type(model).__name__,
    "policy": model.policy_class.__name__,
    "n_steps": model.n_steps,
    "batch_size": model.batch_size,
    "learning_rate": model.lr_schedule(1.0),
    "ent_coef": model.ent_coef,
    "gamma": model.gamma,
    "gae_lambda": model.gae_lambda,
    "vf_coef": model.vf_coef,
}
df = pd.DataFrame([hyperparams])
df.to_csv("tables/hyperparams.csv", index=False)

reader = SummaryReader("tensorboard_logs/")
df = reader.scalars 

metric_tags = [
    "rollout/ep_rew_mean",
    "rollout/success_rate",
    "train/approx_kl",
    "train/clip_fraction",
    "train/entropy_loss",
    "train/explained_variance",
    "train/learning_rate",
    "train/loss",
    "train/policy_gradient_loss",
    "train/std",
    "train/value_loss"
]

final_metrics = {}
for tag in metric_tags:
    series = df[df["tag"] == tag]
    if not series.empty:
        final_value = series.iloc[-1]["value"]
        final_metrics[tag.split("/")[-1]] = final_value

pd.DataFrame([final_metrics]).to_csv("tables/final_metrics.csv", index=False)

unique_tags = df["tag"].unique()
for tag in unique_tags:
    tag_df = df[df["tag"] == tag].copy()
    tag_df = tag_df[["step", "value"]]
    tag_name = tag.replace("/", "_")
    tag_df.to_csv(f"tables/{tag_name}.csv", index=False)

# Create one large CSV with all metrics (pivoted)
df_wide = df.pivot(index="step", columns="tag", values="value").reset_index()
df_wide.to_csv("tables/all_metrics.csv", index=False)