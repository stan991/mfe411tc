"""Step 7: test whether physics-informed features help (negative result).

Two derived features are added: the reduced pressure P_sat / P_crit, which is a
standard way of expressing how far a state sits from the critical point, and the
ratio q / G, which is a proxy for the enthalpy change across the test section.

The result is negative: none of the three models beats the Ridge model trained on
the five raw variables, because the reduced pressure is a monotonic transform of
saturation pressure for a given fluid and therefore adds collinearity rather than
information. The experiment is kept because the report cites it as evidence that
the missing thermophysical data, not the algorithm, is the limiting factor.
"""

import pathlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pathlib.Path("results").mkdir(exist_ok=True)
df = pd.read_csv("data/clean_data.csv")

# Critical pressure of each fluid in MPa, used to build the reduced pressure
PCRIT = {
    "R134a": 4.059, "CO2": 7.377, "R22": 4.990, "R1234ze(E)": 3.635,
    "R1234yf": 3.382, "R600a": 3.629, "R245fa": 3.651, "Water": 22.064,
    "R236fa": 3.200, "R410A": 4.900, "R407C": 4.630, "Ammonia": 11.333,
    "R290": 4.251, "R32": 5.782,
}

df["P_crit"] = df["refrigerant"].map(PCRIT)
df["Pr"] = df["P_sat_MPa"] / df["P_crit"]          # reduced pressure
df["q_over_G"] = df["q_kW_m2"] / df["G_kg_m2s"]    # heat flux per unit mass flux

print("Fluids without a critical pressure value:", df["P_crit"].isna().sum())
print(df[["refrigerant", "P_crit", "Pr"]].head())

# Extended feature set
FEATURES = ["G_kg_m2s", "q_kW_m2", "Dh_mm", "quality", "P_sat_MPa", "Pr", "q_over_G"]
X = pd.get_dummies(df[FEATURES + ["refrigerant"]], columns=["refrigerant"], dtype=float)
y_log = np.log10(df["h_W_m2K"].values)
y_raw = df["h_W_m2K"].values
groups = df["source_sheet"].values
cv = GroupKFold(n_splits=5)


def score(yt, pl, yr):
    """Return R2, RMSE (log space) and MAPE (physical units)."""
    return (r2_score(yt, pl),
            mean_squared_error(yt, pl) ** 0.5,
            mean_absolute_percentage_error(yr, 10 ** pl) * 100)


models = {
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                          random_state=0, n_jobs=-1),
    "HistGB": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                           random_state=0),
}
rows, oof = [], {}
for name, model in models.items():
    pred = cross_val_predict(model, X, y_log, cv=cv, groups=groups, n_jobs=-1)
    oof[name] = pred
    rows.append([name, *score(y_log, pred, y_raw)])

res = pd.DataFrame(rows, columns=["Model", "R2", "RMSE_log", "MAPE_%"]).round(3)
print("\n=== Grouped cross-validation with the physics-informed features ===")
print(res.to_string(index=False))
res.to_csv("results/model_metrics_v2.csv", index=False, encoding="utf-8-sig")

# Keep the out-of-fold predictions of the best model
best = max(oof, key=lambda k: r2_score(y_log, oof[k]))
print("\nBest model:", best, " R2 =", round(r2_score(y_log, oof[best]), 3))
pd.DataFrame({"h_true": y_raw, "h_pred": 10 ** oof[best], "refrigerant": df["refrigerant"]}) \
  .to_csv("results/predictions_best.csv", index=False, encoding="utf-8-sig")
print("Saved results/model_metrics_v2.csv and results/predictions_best.csv")
