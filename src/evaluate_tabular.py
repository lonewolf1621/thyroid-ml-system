"""Credibility evaluation for the tabular hypothyroid models.

Stratified 5-fold cross-validation with preprocessing fitted inside each
fold, leakage ablations, and out-of-fold calibration / threshold analysis.

Positive class throughout is *hypothyroid* (=1), the opposite of the
training encoding in src/train.py where binaryClass "P" (negative) is 1.

Data: data/hypothyroid.csv if present, otherwise the Garavan hypothyroid
dataset from OpenML (name="hypothyroid", version=1), mapped to the repo's
28 feature columns (TBG dropped, as in training where it is all-missing).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

FEATURES = [
    "age", "sex", "on thyroxine", "query on thyroxine",
    "on antithyroid medication", "sick", "pregnant", "thyroid surgery",
    "I131 treatment", "query hypothyroid", "query hyperthyroid", "lithium",
    "goitre", "tumor", "hypopituitary", "psych", "TSH measured", "TSH",
    "T3 measured", "T3", "TT4 measured", "TT4", "T4U measured", "T4U",
    "FTI measured", "FTI", "TBG measured", "referral source",
]
LABS = ["TSH", "T3", "TT4", "T4U", "FTI"]
# Flags that can encode a clinician's prior suspicion / existing treatment,
# i.e. information that may not exist before a diagnosis is suspected.
SUSPECT_FLAGS = [
    "on thyroxine", "query on thyroxine", "on antithyroid medication",
    "query hypothyroid", "query hyperthyroid", "referral source",
]


def load_frame(csv_path: str | None = None) -> tuple[pd.DataFrame, pd.Series, str]:
    """Return (X, y_hypothyroid, provenance)."""
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path).replace("?", np.nan)
        df = df.drop_duplicates().dropna(axis=1, how="all")
        y = (df["binaryClass"] != "P").astype(int)  # P = negative majority
        X = df.drop(columns=["binaryClass"])
        provenance = f"local file {csv_path}"
    else:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(name="hypothyroid", version=1, as_frame=True)
        df = bunch.data.copy()
        df.columns = [c.replace("_", " ") for c in df.columns]
        y = (bunch.target != "negative").astype(int)
        X = df.drop(columns=["TBG"], errors="ignore")
        provenance = "OpenML hypothyroid v1 (Garavan Institute / UCI)"
    for col in X.columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        # Keep categorical columns as plain strings; numeric where most parse.
        X[col] = converted if converted.notna().mean() > 0.5 else X[col].astype(object)
    return X[FEATURES], y.reset_index(drop=True), provenance


def make_pipeline(model, X: pd.DataFrame) -> Pipeline:
    numeric = X.select_dtypes(include=["int64", "float64"]).columns
    categorical = X.select_dtypes(include=["object", "category"]).columns
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]),
         categorical),
    ])
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def models() -> dict:
    return {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1),
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.sum():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def calibration_bins(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.sum():
            rows.append({
                "bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()),
                "mean_predicted": round(float(p[mask].mean()), 4),
                "observed_rate": round(float(y[mask].mean()), 4),
            })
    return rows


def threshold_table(y: np.ndarray, p: np.ndarray) -> list[dict]:
    rows = []
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        rows.append({
            "threshold": t,
            "sensitivity": round(tp / (tp + fn), 4) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 4) if tn + fp else None,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        })
    return rows


def cross_validate(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> dict:
    """Out-of-fold predictions + per-fold metrics for every model."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = {}
    for name, model in models().items():
        oof = np.zeros(len(y))
        fold_auc, fold_bal = [], []
        for train_idx, test_idx in skf.split(X, y):
            pipe = make_pipeline(model.__class__(**model.get_params()), X)
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            proba = pipe.predict_proba(X.iloc[test_idx])
            pos = list(pipe.classes_).index(1)
            oof[test_idx] = proba[:, pos]
            fold_auc.append(roc_auc_score(y.iloc[test_idx], oof[test_idx]))
            fold_bal.append(balanced_accuracy_score(
                y.iloc[test_idx], (oof[test_idx] >= 0.5).astype(int)))
        tn, fp, fn, tp = confusion_matrix(y, (oof >= 0.5).astype(int)).ravel()
        results[name] = {
            "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
            "fold_roc_auc_mean": round(float(np.mean(fold_auc)), 4),
            "fold_roc_auc_std": round(float(np.std(fold_auc)), 4),
            "fold_balanced_accuracy_mean": round(float(np.mean(fold_bal)), 4),
            "fold_balanced_accuracy_std": round(float(np.std(fold_bal)), 4),
            "sensitivity_at_0.5": round(float(tp / (tp + fn)), 4),
            "specificity_at_0.5": round(float(tn / (tn + fp)), 4),
            "brier_score": round(float(brier_score_loss(y, oof)), 4),
            "ece_10bin": round(expected_calibration_error(y.values, oof), 4),
            "calibration_bins": calibration_bins(y.values, oof),
            "thresholds": threshold_table(y.values, oof),
            "_oof": oof,
        }
    return results


def ablation_auc(X: pd.DataFrame, y: pd.Series) -> dict:
    """RandomForest OOF AUC with suspect feature groups removed."""
    variants = {
        "all_features": FEATURES,
        "no_TSH": [c for c in FEATURES if c != "TSH"],
        "no_FTI": [c for c in FEATURES if c != "FTI"],
        "no_TSH_no_FTI": [c for c in FEATURES if c not in ("TSH", "FTI")],
        "labs_only": LABS,
        "no_suspect_flags": [c for c in FEATURES if c not in SUSPECT_FLAGS],
        "no_labs": [c for c in FEATURES if c not in LABS],
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    out = {}
    for label, cols in variants.items():
        oof = np.zeros(len(y))
        for train_idx, test_idx in skf.split(X[cols], y):
            pipe = make_pipeline(
                RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1), X[cols])
            pipe.fit(X[cols].iloc[train_idx], y.iloc[train_idx])
            oof[test_idx] = pipe.predict_proba(X[cols].iloc[test_idx])[:, 1]
        out[label] = round(float(roc_auc_score(y, oof)), 4)
    return out


def duplicate_report(X: pd.DataFrame, y: pd.Series) -> dict:
    frame = X.assign(_y=y.values)
    exact = int(frame.duplicated().sum())
    hashes = pd.util.hash_pandas_object(X, index=False)
    counts = hashes.value_counts()
    dupe_hashes = counts[counts > 1].index
    mask = hashes.isin(dupe_hashes)
    conflicting = 0
    if mask.any():
        conflicting = int(
            frame[mask].groupby(hashes[mask])["_y"].nunique().gt(1).sum())
    return {
        "exact_duplicate_rows": exact,
        "rows_sharing_identical_features": int(mask.sum()),
        "identical_feature_groups_with_conflicting_labels": conflicting,
    }


def feature_importance(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    pipe = make_pipeline(RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1), X)
    pipe.fit(X, y)
    names = pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = pipe.named_steps["classifier"].feature_importances_
    ranked = sorted(zip(names, importances), key=lambda t: -t[1])[:10]
    return [{"feature": str(n), "importance": round(float(v), 4)} for n, v in ranked]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/hypothyroid.csv")
    parser.add_argument("--out", default="docs/results/tabular_credibility.json")
    args = parser.parse_args()

    X, y, provenance = load_frame(args.csv)
    results = cross_validate(X, y)
    report = {
        "provenance": provenance,
        "n_rows": int(len(y)),
        "n_hypothyroid": int(y.sum()),
        "prevalence_hypothyroid": round(float(y.mean()), 4),
        "positive_class": "hypothyroid",
        "cv": "stratified 5-fold, shuffle, random_state=42, preprocessing inside folds",
        "duplicates": duplicate_report(X, y),
        "models": {k: {kk: vv for kk, vv in v.items() if kk != "_oof"}
                   for k, v in results.items()},
        "ablation_random_forest_oof_auc": ablation_auc(X, y),
        "random_forest_top_features_full_fit": feature_importance(X, y),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
