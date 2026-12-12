"""Step 4: describe the target variable and its variation between fluids.

Figure 1 compares the measured heat transfer coefficient on its original scale
with the same values after a log10 transformation; the second panel motivates
the log transform used for modelling. Figure 2 shows the distribution of h for
each working fluid, ordered by median.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # render to file instead of opening a window
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/clean_data.csv")
sns.set_theme(style="whitegrid")

# ---------- Figure 1: distribution of h, raw and log-transformed ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].hist(df["h_W_m2K"], bins=60, color="#4C72B0")
axes[0].set_xlabel("h (W m$^{-2}$ K$^{-1}$)")
axes[0].set_ylabel("Count")
axes[0].set_title("(a) Raw h")

axes[1].hist(np.log10(df["h_W_m2K"]), bins=60, color="#DD8452")
axes[1].set_xlabel("log10(h)")
axes[1].set_ylabel("Count")
axes[1].set_title("(b) log10(h)")

fig.tight_layout()
fig.savefig("results/fig1_h_distribution.png", dpi=300)
print("Saved results/fig1_h_distribution.png")

# ---------- Figure 2: distribution of h per fluid ----------
# Order the boxes by median heat transfer coefficient (highest first)
order = df.groupby("refrigerant")["h_W_m2K"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.boxplot(data=df, x="refrigerant", y="h_W_m2K", order=order, ax=ax, color="#8CBED6")
ax.set_yscale("log")                     # logarithmic axis: h spans two decades
ax.set_xlabel("Refrigerant")
ax.set_ylabel("h (W m$^{-2}$ K$^{-1}$)")
ax.set_title("Heat transfer coefficient by refrigerant")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.tight_layout()
fig.savefig("results/fig2_h_by_refrigerant.png", dpi=300)
print("Saved results/fig2_h_by_refrigerant.png")
