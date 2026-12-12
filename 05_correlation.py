"""Step 5: rank the predictors by their monotonic association with h.

Spearman rank correlation is used because the relationship between the operating
variables and h is monotonic but non-linear, and a rank coefficient is not
dominated by the few very large values at the top of the h range. Figure 3 shows
the full correlation matrix; Figure 4 is an exploratory scatter of h against
mass flux, coloured by heat flux.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

pathlib.Path("results").mkdir(exist_ok=True)
df = pd.read_csv("data/clean_data.csv")

# Numeric columns entering the correlation analysis
num = ["G_kg_m2s", "q_kW_m2", "Dh_mm", "quality", "P_sat_MPa", "h_W_m2K"]

# ---------- Correlation coefficients ranked by absolute value ----------
corr = df[num].corr(method="spearman")
print("Correlation with h (absolute value, descending):")
print(corr["h_W_m2K"].drop("h_W_m2K").sort_values(key=abs, ascending=False).round(3))

# ---------- Figure 3: correlation heat map ----------
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            square=True, ax=ax)
ax.set_title("Spearman correlation")
fig.tight_layout()
fig.savefig("results/fig3_correlation.png", dpi=300)

# ---------- Figure 4: h against mass flux, coloured by heat flux ----------
fig, ax = plt.subplots(figsize=(6.5, 4.5))
sc = ax.scatter(df["G_kg_m2s"], df["h_W_m2K"], c=df["q_kW_m2"],
                s=6, alpha=0.5, cmap="viridis")
ax.set_xlabel("Mass flux G (kg m$^{-2}$ s$^{-1}$)")
ax.set_ylabel("h (W m$^{-2}$ K$^{-1}$)")
ax.set_yscale("log")
ax.set_title("h vs mass flux (colour = heat flux)")
fig.colorbar(sc, label="Heat flux q (kW m$^{-2}$)")
fig.tight_layout()
fig.savefig("results/fig4_h_vs_G.png", dpi=300)

print("Saved results/fig3_correlation.png")
print("Saved results/fig4_h_vs_G.png")
