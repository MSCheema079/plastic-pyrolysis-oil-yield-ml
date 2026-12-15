"""
Backend: data loading, model training, prediction and engineering analysis
for the plastic-pyrolysis oil-yield app.

The models and hyper-parameters are exactly those selected in Stage 2
(stage2_ml_pipeline.py). The cleaned dataset (data/pyrolysis_clean.csv) is the
output of the Stage-2 cleaning steps: parsing, mass-balance filtering and
duplicate removal.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA = Path(__file__).parent / "data" / "pyrolysis_clean.csv"

POLYMERS = ["HDPE", "LDPE", "PP", "PS", "PVC", "PET"]
NUM = POLYMERS + ["T_C", "HR_Cmin", "log_particle_mm", "log_feed_g"]
FEATURES = NUM + ["catalyst", "reactor"]
REACTORS = ["Batch", "Semi-batch", "Fixed bed", "Fluidized bed", "Tubular", "Other"]

# Readable names for the inputs (used in importance plots)
LABELS = {"HDPE": "HDPE content", "LDPE": "LDPE content", "PP": "PP content",
          "PS": "PS content", "PVC": "PVC content", "PET": "PET content",
          "T_C": "Temperature", "HR_Cmin": "Heating rate",
          "log_particle_mm": "Particle size", "log_feed_g": "Feed mass",
          "catalyst": "Catalyst", "reactor": "Reactor type"}

# Hyper-parameters found by RandomizedSearchCV in Stage 2
GB_PARAMS = dict(n_estimators=541, learning_rate=0.11545284383427667, max_depth=2,
                 max_features=0.8, min_samples_leaf=2, subsample=0.9849789179768444,
                 random_state=SEED)
RF_PARAMS = dict(n_estimators=710, max_depth=12, max_features=0.4, min_samples_leaf=2,
                 min_samples_split=7, bootstrap=False, random_state=SEED, n_jobs=-1)


def load_data():
    df = pd.read_csv(DATA)
    df["log_feed_g"] = np.log10(df["feed_g"])
    df["log_particle_mm"] = np.log10(df["particle_mm"])
    return df


def _pipeline(model):
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUM),
        ("bin", "passthrough", ["catalyst"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["reactor"]),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def _metrics(y, p):
    return {"R2": r2_score(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": mean_absolute_error(y, p)}


def train_all():
    """Train all models on the Stage-2 split and return everything the app needs."""
    df = load_data()
    X, y = df[FEATURES], df["oil_yield"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=pd.qcut(y, 5, labels=False))

    models = {
        "Ridge regression (reference)": _pipeline(Ridge(alpha=1.0)),
        "Random Forest – default (baseline)": _pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1)),
        "Random Forest – tuned": _pipeline(RandomForestRegressor(**RF_PARAMS)),
        "Gradient Boosting – tuned (final)": _pipeline(GradientBoostingRegressor(**GB_PARAMS)),
    }
    cv = KFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        cv_pred = cross_val_predict(m, X_tr, y_tr, cv=cv, n_jobs=-1)
        tr, te, cvm = _metrics(y_tr, m.predict(X_tr)), _metrics(y_te, m.predict(X_te)), _metrics(y_tr, cv_pred)
        rows.append({"Model": name, "Train R²": tr["R2"], "CV R²": cvm["R2"], "CV RMSE": cvm["RMSE"],
                     "Test R²": te["R2"], "Test RMSE": te["RMSE"], "Test MAE": te["MAE"]})
    final = models["Gradient Boosting – tuned (final)"]
    base = models["Random Forest – default (baseline)"]

    pi = permutation_importance(final, X_te, y_te, n_repeats=20, random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=-1)
    importance = (pd.DataFrame({"feature": [LABELS[f] for f in FEATURES],
                                "importance": pi.importances_mean, "std": pi.importances_std})
                  .sort_values("importance"))

    return {"df": df, "X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te,
            "final": final, "baseline": base, "metrics": pd.DataFrame(rows),
            "importance": importance,
            "pred_te": final.predict(X_te), "pred_te_base": base.predict(X_te),
            "pred_tr": final.predict(X_tr)}


def make_input(comp, T, hr, particle, feed, catalyst, reactor):
    """Build a one-row feature frame from user inputs (composition normalised to 100 %)."""
    total = sum(comp.values())
    row = {p: 100 * comp[p] / total for p in POLYMERS}
    row.update({"T_C": T, "HR_Cmin": hr, "log_particle_mm": np.log10(particle),
                "log_feed_g": np.log10(feed), "catalyst": int(catalyst), "reactor": reactor})
    return pd.DataFrame([row])[FEATURES]


def sweep(model, base_row, column, values, transform=None):
    """Predicted yield when one input is varied and all others are held fixed."""
    grid = pd.concat([base_row] * len(values), ignore_index=True)
    grid[column] = transform(np.asarray(values)) if transform else values
    return model.predict(grid[FEATURES])


def domain_warnings(row, df):
    """Applicability-domain checks: is the user asking the model to extrapolate?"""
    w = []
    T = row["T_C"].iloc[0]
    if T < df["T_C"].min() or T > df["T_C"].max():
        w.append(f"Temperature {T:.0f} °C is outside the training range "
                 f"({df['T_C'].min():.0f}–{df['T_C'].max():.0f} °C).")
    for p in POLYMERS:
        share = row[p].iloc[0]
        n = (df[p] >= 50).sum()
        if share >= 50 and n < 10:
            w.append(f"Only {n} experiments in the database are rich in {p} (≥50 wt %): "
                     f"the prediction for this feed is less reliable.")
    if row["catalyst"].iloc[0] == 1 and row["reactor"].iloc[0] in ("Tubular", "Other"):
        n = ((df["catalyst"] == 1) & (df["reactor"] == row["reactor"].iloc[0])).sum()
        if n < 5:
            w.append(f"Few catalytic runs in a {row['reactor'].iloc[0].lower()} reactor ({n}).")
    return w
