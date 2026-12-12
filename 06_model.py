"""Step 6: train three models and compare two validation schemes.

Models: a per-fluid median baseline, a Ridge regression and a random forest.
Validation: GroupKFold with the source sheet as the group, so that every record
of a study stays in one fold and the model is always tested on experiments it
has never seen. The same random forest is then retrained on a random split, in
order to quantify how much accuracy the leakage between records of the same rig
can create.

Target: log10(h), because h spans almost two orders of magnitude.
"""

import pathlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pathlib.Path("results").mkdir(exist_ok=True)
df = pd.read_csv("data/clean_data.csv")

# Feature matrix: five operating variables plus one-hot encoded fluids
FEATURES = ["G_kg_m2s", "q_kW_m2", "Dh_mm", "quality", "P_sat_MPa"]
X = pd.get_dummies(df[FEATURES + ["refrigerant"]], columns=["refrigerant"], dtype=float)
y_log = np.log10(df["h_W_m2K"].values)      # modelling target
y_raw = df["h_W_m2K"].values                # original scale, for MAPE
groups = df["source_sheet"].values          # grouping label for validation

cv = GroupKFold(n_splits=5)


def score(y_true_log, pred_log, y_true_raw):
    """Return R2 in log space, RMSE in log space and MAPE in physical units."""
    return (
        r2_score(y_true_log, pred_log),
        mean_squared_error(y_true_log, pred_log) ** 0.5,
        mean_absolute_percentage_error(y_true_raw, 10 ** pred_log) * 100,
    )


rows = []

# ---------- Baseline: median log10(h) of each fluid, taken from the training folds ----------
pred_base = np.zeros_like(y_log)
ref = df["refrigerant"].values
for tr, te in cv.split(X, y_log, groups):
    global_med = np.median(y_log[tr])       # fallback for fluids absent from training
    for i in te:
        vals = y_log[tr][ref[tr] == ref[i]]
        pred_base[i] = np.median(vals) if len(vals) else global_med
rows.append(["Baseline (per-fluid median)", *score(y_log, pred_base, y_raw)])

# ---------- Learned models ----------
models = {
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                          random_state=0, n_jobs=-1),
}
oof = {}
for name, model in models.items():
    # Out-of-fold predictions: every record is predicted exactly once
    pred = cross_val_predict(model, X, y_log, cv=cv, groups=groups, n_jobs=-1)
    oof[name] = pred
    rows.append([name, *score(y_log, pred, y_raw)])

res = pd.DataFrame(rows, columns=["Model", "R2", "RMSE_log", "MAPE_%"]).round(3)
print("\n=== Grouped cross-validation (5 folds, grouped by source) ===")
print(res.to_string(index=False))
res.to_csv("results/model_metrics.csv", index=False, encoding="utf-8-sig")

# ---------- Control experiment: what a random split would report ----------
Xtr, Xte, ytr, yte = train_test_split(X, y_log, test_size=0.25, random_state=0)
rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
rf.fit(Xtr, ytr)
r2_random = r2_score(yte, rf.predict(Xte))
r2_group = res.loc[res["Model"] == "Random forest", "R2"].iloc[0]
print(f"\nRandom split R2 = {r2_random:.3f}")
print(f"Grouped split R2 = {r2_group:.3f}   (difference {r2_random - r2_group:+.3f}, "
      "the inflation caused by leakage)")

# Save the out-of-fold random forest predictions for later plotting
pd.DataFrame({"h_true": y_raw, "h_pred_rf": 10 ** oof["Random forest"],
              "refrigerant": ref}).to_csv("results/predictions_rf.csv",
                                          index=False, encoding="utf-8-sig")
print("\nSaved results/model_metrics.csv and results/predictions_rf.csv")
