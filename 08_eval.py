"""Step 8: evaluate the selected model and explain its behaviour.

Three outputs are produced: a parity plot of predicted against measured h under
grouped cross-validation, the permutation importance of each predictor computed
on held-out sources, and the standardised Ridge coefficients, which give the
direction of each effect.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pathlib.Path("results").mkdir(exist_ok=True)
df = pd.read_csv("data/clean_data.csv")

FEATURES = ["G_kg_m2s", "q_kW_m2", "Dh_mm", "quality", "P_sat_MPa"]
X = pd.get_dummies(df[FEATURES + ["refrigerant"]], columns=["refrigerant"], dtype=float)
y_log = np.log10(df["h_W_m2K"].values)
groups = df["source_sheet"].values

ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

# ---------- Figure 5: parity plot from out-of-fold predictions ----------
pred_log = cross_val_predict(ridge, X, y_log, cv=GroupKFold(5), groups=groups, n_jobs=-1)
r2 = r2_score(y_log, pred_log)

fig, ax = plt.subplots(figsize=(5.2, 5))
ax.scatter(10 ** y_log, 10 ** pred_log, s=6, alpha=0.35, color="#4C72B0", edgecolors="none")
lim = [400, 60000]
ax.plot(lim, lim, "k--", lw=1, label="1:1 line")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Experimental h (W m$^{-2}$ K$^{-1}$)")
ax.set_ylabel("Predicted h (W m$^{-2}$ K$^{-1}$)")
ax.set_title(f"Group cross-validation (R$^2$ = {r2:.3f})")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig("results/fig5_parity.png", dpi=300)
print("R2 (grouped CV) =", round(r2, 3), " Saved fig5_parity.png")

# ---------- Figure 6: permutation importance on held-out sources ----------
# Fit on 75 per cent of the sources and measure the loss of R2 on the rest
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
tr, te = next(gss.split(X, y_log, groups))
ridge.fit(X.iloc[tr], y_log[tr])
imp = permutation_importance(ridge, X.iloc[te], y_log[te],
                             n_repeats=10, random_state=0, scoring="r2")
s = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
print("\nPermutation importance (top 10):")
print(s.head(10).round(4).to_string())
s.to_csv("results/importance.csv", encoding="utf-8-sig")

top = s.head(10)[::-1]
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.barh(top.index, top.values, color="#55A868")
ax.set_xlabel("Permutation importance (drop in R$^2$)")
ax.set_title("Feature importance (Ridge, held-out sources)")
fig.tight_layout()
fig.savefig("results/fig6_importance.png", dpi=300)
print("Saved fig6_importance.png")

# ---------- Ridge coefficients: sign and relative size of each effect ----------
coefs = pd.Series(ridge.named_steps["ridge"].coef_, index=X.columns)
print("\nRidge coefficients (positive = raises h, negative = lowers h):")
print(coefs.sort_values(key=abs, ascending=False).head(10).round(4).to_string())
