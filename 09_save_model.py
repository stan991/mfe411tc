"""Step 9: persist the fitted model and inspect it.

The pipeline is fitted on the whole cleaned table, saved with joblib, reloaded,
and used to predict a single record. Printing the steps, the intercept and the
coefficients shows what the model actually contains: standardisation followed by
a weighted sum, applied to log10(h).
"""

import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pathlib.Path("results").mkdir(exist_ok=True)
df = pd.read_csv("data/clean_data.csv")

FEATURES = ["G_kg_m2s", "q_kW_m2", "Dh_mm", "quality", "P_sat_MPa"]
X = pd.get_dummies(df[FEATURES + ["refrigerant"]], columns=["refrigerant"], dtype=float)
y_log = np.log10(df["h_W_m2K"].values)

# Fit the final pipeline on all available records
model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
model.fit(X, y_log)

# ---------- What the model is made of ----------
print("Pipeline steps:")
for name, step in model.steps:
    print("  -", name, ":", type(step).__name__)

# ---------- Intercept and coefficients ----------
coefs = pd.Series(model.named_steps["ridge"].coef_, index=X.columns)
print("\nIntercept:", round(model.named_steps["ridge"].intercept_, 4))
print("\nCoefficients (sorted by absolute value):")
print(coefs.sort_values(key=abs, ascending=False).round(4).to_string())

# ---------- Save the model together with the column order ----------
joblib.dump({"model": model, "features": list(X.columns)},
            "results/model_ridge.joblib")
print("\nSaved results/model_ridge.joblib")

# ---------- Reload and predict one record ----------
obj = joblib.load("results/model_ridge.joblib")
row = df.iloc[[0]]
Xnew = pd.get_dummies(row[FEATURES + ["refrigerant"]],
                      columns=["refrigerant"], dtype=float)
Xnew = Xnew.reindex(columns=obj["features"], fill_value=0)   # align the columns

pred_h = 10 ** obj["model"].predict(Xnew)[0]
print("\nPrediction for the first record:")
print("  fluid:", row["refrigerant"].iloc[0])
print("  measured h =", round(row["h_W_m2K"].iloc[0], 1))
print("  predicted h =", round(pred_h, 1))
