"""
Clinical Tabular XAI Stability — Factorial Experiment Pipeline (v1.4)
=====================================================================
Runs:
  - E1 (B0): DummyClassifier (prior)
  - E2 (B1): LogisticRegression (Median + StandardScaler, None)
  - E4 (Factorial): 4 clinical datasets x 3 imputations (Median, KNN, Iterative)
                    x 3 imbalance strategies (None, ClassW, SMOTE/SMOTENC)
                    x 3 tree models (RandomForest, XGBoost, LightGBM)
                    under 5-fold StratifiedKFold CV (540 model fits).
  - E5 (Noise Floor): Reference (Median + None) re-run with seed + 1000
                      (60 model fits) to separate preprocessing shift from
                      model randomness.

All scaling, imputation, and resampling steps are strictly fit inside each
training fold to prevent data leakage.

Usage:
    python src/run_experiments.py --seed 42 --folds 5
"""

import argparse
import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, SMOTENC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap




# ---------------------------------------------------------------------------
# 1. Dataset Loaders (aligned with Stage 5 EDA & Leakage Audit)
# ---------------------------------------------------------------------------

def load_ckd(data_dir="data"):
    df = pd.read_csv(
        os.path.join(data_dir, "ckd.csv"),
        na_values=["?", " ?", "? ", "NA", "", "\t?"],
    )
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["nan", "?", ""]), col] = np.nan

    y = (df["class"] == "ckd").astype(int).values
    X = df.drop(columns=["class"]).copy()

    cat_cols = []
    for col in X.columns:
        if X[col].dtype == "object":
            num = pd.to_numeric(X[col], errors="coerce")
            if num.notna().sum() > X[col].notna().sum() * 0.8:
                X[col] = num
            else:
                vals = sorted(X[col].dropna().unique())
                X[col] = X[col].map({v: i for i, v in enumerate(vals)})
                cat_cols.append(col)
    return X, y, cat_cols


def load_cervical(data_dir="data"):
    df = pd.read_csv(
        os.path.join(data_dir, "cervical_cancer.csv"),
        na_values=["?", " ?", "? ", "NA", ""],
    )
    # Remove 23 exact duplicates before CV to prevent train/test leakage
    df = df.drop_duplicates().reset_index(drop=True)
    y = df["Biopsy"].astype(int).values

    # Drop target leakage columns and >90% missing columns
    drop_cols = [
        "Biopsy",
        "Hinselmann",
        "Schiller",
        "Citology",
        "STDs: Time since first diagnosis",
        "STDs: Time since last diagnosis",
    ]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

    # Drop zero-variance columns
    zero_var = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    X = X.drop(columns=zero_var)

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    cat_cols = [c for c in X.columns if X[c].dropna().nunique() <= 2]
    import re
    mapping = {c: re.sub(r'[^A-Za-z0-9_]', '_', c) for c in X.columns}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Feature name collision")
    return X.rename(columns=mapping), y, [mapping[c] for c in cat_cols]


def load_pima(data_dir="data"):
    df = pd.read_csv(os.path.join(data_dir, "pima_diabetes.csv"))
    y = (df["class"] == "tested_positive").astype(int).values
    X = df.drop(columns=["class"]).copy()
    # Replace physiologically impossible zeros with NaN
    for col in ["plas", "pres", "skin", "insu", "mass"]:
        X.loc[X[col] == 0, col] = np.nan
    return X, y, []


def load_framingham(data_dir="data"):
    df = pd.read_csv(os.path.join(data_dir, "framingham.csv"))
    y = df["TenYearCHD"].astype(int).values
    X = df.drop(columns=["TenYearCHD"]).copy()
    cat_cols = [c for c in X.columns if X[c].dropna().nunique() <= 2] + ["education"]
    return X, y, cat_cols


DATASET_LOADERS = {
    "ckd": load_ckd,
    "cervical": load_cervical,
    "pima": load_pima,
    "framingham": load_framingham,
}


# ---------------------------------------------------------------------------
# 2. Preprocessing Helpers (Fit on Train Fold Only)
# ---------------------------------------------------------------------------

def impute_fold(X_tr, X_te, cat_cols, method, seed):
    cols = list(X_tr.columns)
    num_cols = [c for c in cols if c not in cat_cols]
    X_tr_out = X_tr.copy()
    X_te_out = X_te.copy()

    if method == "Median":
        if num_cols:
            imp_num = SimpleImputer(strategy="median")
            X_tr_out[num_cols] = imp_num.fit_transform(X_tr_out[num_cols])
            X_te_out[num_cols] = imp_num.transform(X_te_out[num_cols])
        if cat_cols:
            imp_cat = SimpleImputer(strategy="most_frequent")
            X_tr_out[cat_cols] = imp_cat.fit_transform(X_tr_out[cat_cols])
            X_te_out[cat_cols] = imp_cat.transform(X_te_out[cat_cols])

    elif method == "KNN":
        scaler = StandardScaler()
        tr_scaled = scaler.fit_transform(X_tr_out)
        te_scaled = scaler.transform(X_te_out)
        imp = KNNImputer(n_neighbors=5)
        tr_imp = scaler.inverse_transform(imp.fit_transform(tr_scaled))
        te_imp = scaler.inverse_transform(imp.transform(te_scaled))
        X_tr_out = pd.DataFrame(tr_imp, columns=cols, index=X_tr.index)
        X_te_out = pd.DataFrame(te_imp, columns=cols, index=X_te.index)
        for c in cat_cols:
            X_tr_out[c] = X_tr_out[c].map(lambda v: min(X_tr[c].dropna().unique(), key=lambda x: abs(x-v)))
            X_te_out[c] = X_te_out[c].map(lambda v: min(X_tr[c].dropna().unique(), key=lambda x: abs(x-v)))

    elif method == "Iterative":
        imp = IterativeImputer(max_iter=10, random_state=seed)
        X_tr_out = pd.DataFrame(imp.fit_transform(X_tr_out), columns=cols, index=X_tr.index)
        X_te_out = pd.DataFrame(imp.transform(X_te_out), columns=cols, index=X_te.index)
        for c in cat_cols:
            X_tr_out[c] = X_tr_out[c].map(lambda v: min(X_tr[c].dropna().unique(), key=lambda x: abs(x-v)))
            X_te_out[c] = X_te_out[c].map(lambda v: min(X_tr[c].dropna().unique(), key=lambda x: abs(x-v)))
    else:
        raise ValueError(f"Unknown imputation method: {method}")

    return X_tr_out, X_te_out


def resample_fold(X_tr, y_tr, cat_cols, strategy, seed):
    if strategy != "SMOTE":
        return X_tr, y_tr

    cols = list(X_tr.columns)
    min_count = int(np.bincount(y_tr).min())
    k_neighbors = min(5, max(1, min_count - 1))

    if cat_cols:
        cat_idx = [cols.index(c) for c in cat_cols]
        sampler = SMOTENC(
            categorical_features=cat_idx,
            k_neighbors=k_neighbors,
            random_state=seed,
        )
    else:
        sampler = SMOTE(k_neighbors=k_neighbors, random_state=seed)

    num_cols = [c for c in cols if c not in cat_cols]
    scaled = X_tr.copy().astype(float)
    scaler = StandardScaler()
    scaled[num_cols] = scaler.fit_transform(scaled[num_cols])
    X_res, y_res = sampler.fit_resample(scaled, y_tr)
    X_res = pd.DataFrame(X_res, columns=cols)
    X_res[num_cols] = scaler.inverse_transform(X_res[num_cols])
    return X_res, y_res


def build_tree_model(model_name, imbalance, y_tr, model_seed, n_estimators=100):
    n_pos = max(1, int((y_tr == 1).sum()))
    n_neg = max(1, int((y_tr == 0).sum()))
    use_cw = imbalance == "ClassW"

    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced" if use_cw else None,
            random_state=model_seed,
            n_jobs=1,
        )
    elif model_name == "XGB":
        return XGBClassifier(
            n_estimators=n_estimators,
            scale_pos_weight=(n_neg / n_pos) if use_cw else 1.0,
            eval_metric="logloss",
            random_state=model_seed,
            n_jobs=1,
        )
    elif model_name == "LGBM":
        return LGBMClassifier(
            n_estimators=n_estimators,
            class_weight="balanced" if use_cw else None,
            random_state=model_seed,
            verbose=-1,
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# 3. TreeSHAP & Stability Metrics
# ---------------------------------------------------------------------------

def compute_global_shap(model, X_te):
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
    sv = explainer.shap_values(X_te)
    if isinstance(sv, list):
        arr = np.asarray(sv[1])
    else:
        arr = np.asarray(sv)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return np.mean(np.abs(arr), axis=0)


def top_k_jaccard(imp_a, imp_b, k=5):
    imp_a, imp_b = np.asarray(imp_a), np.asarray(imp_b)
    k_eff = min(k, len(imp_a))
    top_a = set(np.argsort(-imp_a, kind="stable")[:k_eff])
    top_b = set(np.argsort(-imp_b, kind="stable")[:k_eff])
    return len(top_a & top_b) / len(top_a | top_b)


def stability_metrics(imp_ref, imp_cmp, k=5):
    rho, _ = spearmanr(imp_ref, imp_cmp)
    tau, _ = kendalltau(imp_ref, imp_cmp)
    jacc = top_k_jaccard(imp_ref, imp_cmp, k=k)
    return float(rho), float(tau), float(jacc)


def evaluate_predictions(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0,1])),
    }


# ---------------------------------------------------------------------------
# 4. Main Experiment Runner
# ---------------------------------------------------------------------------

def run_all(seed=42, n_folds=5, data_dir="data", out_dir="reports/results", datasets=None, n_estimators=100, shap_sample=None, only_fold=None):
    os.makedirs(out_dir, exist_ok=True)
    imputations = ["Median", "KNN", "Iterative"]
    imbalances = ["None", "ClassW", "SMOTE"]
    models = ["RF", "XGB", "LGBM"]
    noise_seed = seed + 1000

    baseline_rows = []
    perf_rows = []
    stability_rows = []
    noise_rows = []
    importance_rows = []

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for ds_name, loader in DATASET_LOADERS.items():
        if datasets and ds_name not in datasets:
            continue
        X, y, cat_cols = loader(data_dir)
        print(f"\n[{ds_name.upper()}] shape={X.shape}, pos={y.sum()}/{len(y)} ({y.mean():.3f})")

        ref_shap = {}

        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y), start=1):
            if only_fold is not None and fold_idx != only_fold:
                continue
            X_tr_raw, X_te_raw = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr_raw, y_te = y[tr_idx], y[te_idx]

            shap_idx = np.arange(len(y_te)) if shap_sample is None else np.sort(np.random.default_rng(seed + fold_idx).choice(len(y_te), min(shap_sample, len(y_te)), replace=False))

            # --- Baselines B0 (Dummy) & B1 (LogisticRegression) ---
            X_tr_med, X_te_med = impute_fold(X_tr_raw, X_te_raw, cat_cols, "Median", seed)

            dummy = DummyClassifier(strategy="prior").fit(X_tr_med, y_tr_raw)
            m_b0 = evaluate_predictions(y_te, dummy.predict_proba(X_te_med)[:, 1])
            baseline_rows.append({"dataset": ds_name, "fold": fold_idx, "model": "B0_Dummy", **m_b0})

            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr_med)
            X_te_sc = scaler.transform(X_te_med)
            lr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_sc, y_tr_raw)
            m_b1 = evaluate_predictions(y_te, lr.predict_proba(X_te_sc)[:, 1])
            baseline_rows.append({"dataset": ds_name, "fold": fold_idx, "model": "B1_LogReg", **m_b1})

            # --- Precompute imputed folds ---
            imputed_cache = {"Median": (X_tr_med, X_te_med)}
            for imp_name in ["KNN", "Iterative"]:
                imputed_cache[imp_name] = impute_fold(X_tr_raw, X_te_raw, cat_cols, imp_name, seed)

            # --- Reference (Median + None) & Noise Floor (seed + 1000) ---
            for model_name in models:
                clf_ref = build_tree_model(model_name, "None", y_tr_raw, seed, n_estimators)
                clf_ref.fit(X_tr_med, y_tr_raw)
                m_ref = evaluate_predictions(y_te, clf_ref.predict_proba(X_te_med)[:, 1])
                sv_ref = compute_global_shap(clf_ref, X_te_med.iloc[shap_idx])
                ref_shap[(model_name, fold_idx)] = sv_ref
                importance_rows.extend(dict(dataset=ds_name, fold=fold_idx, model=model_name, imputation="Median", imbalance="None", feature=c, importance=v) for c,v in zip(X.columns,sv_ref))

                perf_rows.append({
                    "dataset": ds_name, "fold": fold_idx, "model": model_name,
                    "imputation": "Median", "imbalance": "None", **m_ref,
                })

                clf_noise = build_tree_model(model_name, "None", y_tr_raw, noise_seed, n_estimators)
                clf_noise.fit(X_tr_med, y_tr_raw)
                sv_noise = compute_global_shap(clf_noise, X_te_med.iloc[shap_idx])
                rho_n, tau_n, jacc_n = stability_metrics(sv_ref, sv_noise, k=5)
                noise_rows.append({
                    "dataset": ds_name, "fold": fold_idx, "model": model_name,
                    "seed_ref": seed, "seed_noise": noise_seed,
                    "spearman_rho": rho_n, "kendall_tau": tau_n, "top5_jaccard": jacc_n,
                })

            # --- Remaining 8 configurations per model ---
            for imp_name in imputations:
                X_tr_imp, X_te_imp = imputed_cache[imp_name]
                for imb_name in imbalances:
                    if imp_name == "Median" and imb_name == "None":
                        continue
                    X_tr_res, y_tr_res = resample_fold(X_tr_imp, y_tr_raw, cat_cols, imb_name, seed)
                    for model_name in models:
                        clf = build_tree_model(model_name, imb_name, y_tr_res, seed, n_estimators)
                        clf.fit(X_tr_res, y_tr_res)
                        m_cfg = evaluate_predictions(y_te, clf.predict_proba(X_te_imp)[:, 1])
                        sv_cfg = compute_global_shap(clf, X_te_imp.iloc[shap_idx])
                        importance_rows.extend(dict(dataset=ds_name, fold=fold_idx, model=model_name, imputation=imp_name, imbalance=imb_name, feature=c, importance=v) for c,v in zip(X.columns,sv_cfg))

                        perf_rows.append({
                            "dataset": ds_name, "fold": fold_idx, "model": model_name,
                            "imputation": imp_name, "imbalance": imb_name, **m_cfg,
                        })

                        rho, tau, jacc = stability_metrics(ref_shap[(model_name, fold_idx)], sv_cfg, k=5)
                        stability_rows.append({
                            "dataset": ds_name, "fold": fold_idx, "model": model_name,
                            "imputation": imp_name, "imbalance": imb_name,
                            "spearman_rho": rho, "kendall_tau": tau, "top5_jaccard": jacc,
                        })

            print(f"  fold {fold_idx}/{n_folds} complete", flush=True)

    pd.DataFrame(importance_rows).to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)
    pd.DataFrame(baseline_rows).to_csv(os.path.join(out_dir, "baseline_results.csv"), index=False)
    pd.DataFrame(perf_rows).to_csv(os.path.join(out_dir, "perf_results.csv"), index=False)
    pd.DataFrame(stability_rows).to_csv(os.path.join(out_dir, "stability_results.csv"), index=False)
    pd.DataFrame(noise_rows).to_csv(os.path.join(out_dir, "noise_floor_results.csv"), index=False)

    print(f"\nDone! Saved results to {out_dir}/")
    print(f"  Model fits (factorial): {len(perf_rows)} | Noise floor fits: {len(noise_rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Clinical XAI Stability Experiments")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42)")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds (default: 5)")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing CSV datasets")
    parser.add_argument("--out-dir", type=str, default="reports/results", help="Directory for output CSVs")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_LOADERS))
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--shap-sample", type=int, default=None)
    parser.add_argument("--only-fold", type=int, default=None)
    args = parser.parse_args()
    run_all(seed=args.seed, n_folds=args.folds, data_dir=args.data_dir, out_dir=args.out_dir, datasets=args.datasets, n_estimators=args.trees, shap_sample=args.shap_sample, only_fold=args.only_fold)
