"""
Stages 2C & 2D: Four-Model Training, Leakage-Free Tuning, Temporal Validation,
and Systematic Ablation Experiments.

Models compared on identical feature matrices:
  1. Random Forest (RandomForestClassifier)
  2. XGBoost (XGBClassifier)
  3. LightGBM (LGBMClassifier)
  4. CatBoost (CatBoostClassifier)

Temporal Split (Zero Leakage):
  - Development Set (2017-2023 outcomes): year_t <= 2022
  - Retrospective Holdout Test Set (2024-2025 outcomes): year_t >= 2023

Hyperparameter Tuning:
  - RandomizedSearchCV (n_iter=20, scoring='roc_auc', random_state=42, n_jobs=-1)
    strictly on Development Set (year_t <= 2022) with LeaveOneGroupOut() grouped by year_t.

Outputs:
  - outputs/tables/exp1_model_benchmark.csv (+ exp1_annual_loyo_folds.csv)
  - outputs/tables/exp2_window_ablation.csv (+ exp2_semiannual_loyo_folds.csv)
  - outputs/tables/exp3_rainfall_ablation.csv
  - outputs/tables/tuned_hyperparameters.json
  - outputs/models/*.joblib, outputs/models/best_model_metadata.json
  - outputs/figures/*.png
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut, RandomizedSearchCV
from xgboost import XGBClassifier

from common import (
    DATASETS_DIR,
    FEATURE_COLS,
    FIGURES_DIR,
    MODELS_DIR,
    NO_RAIN_FEATURE_COLS,
    RANDOM_SEED,
    TABLES_DIR,
    ensure_pipeline_dirs,
)

warnings.filterwarnings("ignore", category=UserWarning)

MODEL_ORDER = ["RandomForest", "XGBoost", "LightGBM", "CatBoost"]
MODEL_PALETTE = {
    "RandomForest": "#2b5c8f",
    "XGBoost": "#d95f02",
    "LightGBM": "#1b9e77",
    "CatBoost": "#7570b3",
}


def load_dataset(csv_path_name: str) -> pd.DataFrame:
    """Load ML dataset (CSV if present, else compact Parquet) with numeric int64 district_id."""
    csv_path = DATASETS_DIR / csv_path_name
    pq_path = csv_path.with_suffix(".parquet")
    df = pd.read_csv(csv_path) if csv_path.exists() else pd.read_parquet(pq_path)
    df["district_id"] = df["district_id"].astype(np.int64)
    df["year_t"] = df["year_t"].astype(np.int64)
    df["target_erosion"] = df["target_erosion"].astype(np.int64)
    return df


def split_development_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strictly causal temporal split:
      - Development Set: year_t <= 2022 (2017-2023 outcomes)
      - Holdout Test Set: year_t >= 2023 (2024-2025 outcomes)
    """
    dev_df = df.loc[df["year_t"] <= 2022].copy().reset_index(drop=True)
    test_df = df.loc[df["year_t"] >= 2023].copy().reset_index(drop=True)
    return dev_df, test_df


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute discrimination, thresholded classification, and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def _get_search_specs() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """
    Base estimators (single-threaded inside RandomizedSearchCV(n_jobs=-1) to avoid
    CPU thread contention) and parameter search spaces.
    """
    return {
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1),
            {
                "n_estimators": [150, 200, 300],
                "max_depth": [8, 12, 16],
                "min_samples_split": [2, 5, 10, 20],
                "min_samples_leaf": [1, 2, 5, 10],
                "max_features": ["sqrt", "log2", 0.5],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=RANDOM_SEED,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=1,
                verbosity=0,
            ),
            {
                "n_estimators": [200, 300, 500, 700],
                "max_depth": [3, 4, 5, 6, 8],
                "learning_rate": [0.02, 0.04, 0.06, 0.10, 0.14],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.75, 0.9, 1.0],
                "min_child_weight": [1, 3, 5, 10],
                "reg_lambda": [0.5, 1.0, 2.0, 5.0],
            },
        ),
        "LightGBM": (
            LGBMClassifier(
                random_state=RANDOM_SEED,
                n_jobs=1,
                verbose=-1,
                force_col_wise=True,
            ),
            {
                "n_estimators": [200, 300, 500, 700],
                "max_depth": [-1, 5, 7, 9, 12],
                "num_leaves": [15, 31, 63, 127],
                "learning_rate": [0.02, 0.04, 0.06, 0.10, 0.14],
                "subsample": [0.7, 0.8, 0.9, 1.0],
                "subsample_freq": [1],
                "colsample_bytree": [0.6, 0.75, 0.9, 1.0],
                "min_child_samples": [10, 20, 40, 80],
                "reg_lambda": [0.0, 0.5, 1.0, 5.0],
            },
        ),
        "CatBoost": (
            CatBoostClassifier(
                random_seed=RANDOM_SEED,
                verbose=0,
                thread_count=1,
                allow_writing_files=False,
            ),
            {
                "iterations": [250, 400, 600],
                "depth": [4, 5, 6, 7],
                "learning_rate": [0.02, 0.04, 0.06, 0.10, 0.14],
                "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
                "subsample": [0.7, 0.85, 1.0],
                "random_strength": [0.5, 1.0, 2.0],
            },
        ),
    }


def _make_multicore_estimator(model_name: str, base_est: Any, params: dict[str, Any]) -> Any:
    """Clone estimator with tuned params and enable multi-core fitting for final refits."""
    est = clone(base_est).set_params(**params)
    if model_name == "CatBoost":
        est.set_params(thread_count=-1)
    else:
        est.set_params(n_jobs=-1)
    return est


def run_cv_and_holdout(
    experiment_label: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    n_iter: int = 20,
    fixed_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Tune each model with RandomizedSearchCV(n_iter=20, LeaveOneGroupOut by year_t)
    strictly on year_t <= 2022 (or evaluate fixed tuned params for ablations),
    compute LOYO-CV fold metrics (mean & std), then refit on full year_t <= 2022
    and evaluate on year_t >= 2023.
    """
    dev_df, test_df = split_development_holdout(df)
    X_dev = dev_df[feature_cols]
    y_dev = dev_df["target_erosion"].to_numpy()
    groups_dev = dev_df["year_t"].to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df["target_erosion"].to_numpy()

    logo = LeaveOneGroupOut()
    specs = _get_search_specs()

    summary_rows = []
    loyo_fold_rows = []
    fitted_models = {}
    best_params_map = {}
    holdout_probs = {}
    loyo_oof_probs = {}

    for model_name in MODEL_ORDER:
        t0 = time.perf_counter()
        base_est, param_dist = specs[model_name]

        if fixed_params is None:
            search = RandomizedSearchCV(
                estimator=base_est,
                param_distributions=param_dist,
                n_iter=n_iter,
                scoring="roc_auc",
                cv=list(logo.split(X_dev, y_dev, groups=groups_dev)),
                random_state=RANDOM_SEED,
                n_jobs=-1,
                refit=False,
                verbose=0,
            )
            search.fit(X_dev, y_dev)
            best_params = search.best_params_
        else:
            best_params = dict(fixed_params[model_name])

        best_params_map[model_name] = best_params

        # Exact LOYO-CV evaluation on Development Set folds
        oof_prob = np.empty(len(dev_df), dtype=np.float64)
        fold_metrics = []
        for tr_idx, val_idx in logo.split(X_dev, y_dev, groups=groups_dev):
            fold_year = int(groups_dev[val_idx][0])
            fold_est = _make_multicore_estimator(model_name, base_est, best_params)
            fold_est.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            val_prob = fold_est.predict_proba(X_dev.iloc[val_idx])[:, 1]
            oof_prob[val_idx] = val_prob

            m = compute_metrics(y_dev[val_idx], val_prob)
            m["experiment"] = experiment_label
            m["model"] = model_name
            m["fold_year_t"] = fold_year
            m["n_val"] = int(len(val_idx))
            fold_metrics.append(m)
            loyo_fold_rows.append(m)

        loyo_oof_probs[model_name] = oof_prob

        # Refit on full Development Set (year_t <= 2022) and evaluate on Holdout (year_t >= 2023)
        final_est = _make_multicore_estimator(model_name, base_est, best_params)
        final_est.fit(X_dev, y_dev)
        fitted_models[model_name] = final_est

        test_prob = final_est.predict_proba(X_test)[:, 1]
        holdout_probs[model_name] = test_prob
        holdout_m = compute_metrics(y_test, test_prob)

        fold_df = pd.DataFrame(fold_metrics)
        row = {
            "experiment": experiment_label,
            "model": model_name,
            "n_features": len(feature_cols),
            "n_dev": len(dev_df),
            "n_holdout": len(test_df),
        }
        for metric_name in ("roc_auc", "pr_auc", "f1", "precision", "recall", "balanced_accuracy", "brier_score"):
            row[f"loyo_mean_{metric_name}"] = round(float(fold_df[metric_name].mean()), 6)
            row[f"loyo_std_{metric_name}"] = round(float(fold_df[metric_name].std(ddof=1)), 6)
            row[f"holdout_{metric_name}"] = round(float(holdout_m[metric_name]), 6)

        summary_rows.append(row)
        elapsed = time.perf_counter() - t0
        print(
            f"  [{experiment_label} | {model_name:12s}] "
            f"LOYO ROC-AUC = {row['loyo_mean_roc_auc']:.4f} +/- {row['loyo_std_roc_auc']:.4f} | "
            f"Holdout ROC-AUC = {row['holdout_roc_auc']:.4f}, PR-AUC = {row['holdout_pr_auc']:.4f}, "
            f"Brier = {row['holdout_brier_score']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "loyo_folds_df": pd.DataFrame(loyo_fold_rows),
        "fitted_models": fitted_models,
        "best_params": best_params_map,
        "holdout_probs": holdout_probs,
        "loyo_oof_probs": loyo_oof_probs,
        "dev_df": dev_df,
        "test_df": test_df,
    }


def _build_window_ablation_table(
    annual_res: dict[str, Any],
    semi_res: dict[str, Any],
) -> pd.DataFrame:
    """
    Build Experiment 2 table comparing Annual Dry-Season vs. 45-Day Semi-Annual
    (Overall, Pre-Monsoon pre->post, and Post-Monsoon post->pre), reporting
    both LOYO-CV mean +/- std (year_t <= 2022) and Holdout (year_t >= 2023).
    """
    rows = []

    # Annual Dry-Season rows
    for _, r in annual_res["summary_df"].iterrows():
        row_dict = r.to_dict()
        row_dict["window"] = "Annual_DrySeason"
        rows.append(row_dict)

    # Semi-Annual overall + Pre-Monsoon (monsoon) + Post-Monsoon (recession)
    dev_df = semi_res["dev_df"]
    test_df = semi_res["test_df"]
    y_dev = dev_df["target_erosion"].to_numpy()
    y_test = test_df["target_erosion"].to_numpy()

    phase_specs = [
        ("SemiAnnual_Overall", None),
        ("SemiAnnual_PreToPost_Monsoon", "monsoon"),
        ("SemiAnnual_PostToPre_Recession", "recession"),
    ]

    for window_label, phase_filter in phase_specs:
        dev_mask = np.ones(len(dev_df), dtype=bool) if phase_filter is None else (dev_df["season_phase"] == phase_filter).to_numpy()
        test_mask = np.ones(len(test_df), dtype=bool) if phase_filter is None else (test_df["season_phase"] == phase_filter).to_numpy()

        for model_name in MODEL_ORDER:
            oof_p = semi_res["loyo_oof_probs"][model_name]
            test_p = semi_res["holdout_probs"][model_name]

            fold_metrics = []
            for yr in sorted(dev_df["year_t"].unique()):
                f_mask = dev_mask & (dev_df["year_t"].to_numpy() == yr)
                if np.any(f_mask):
                    fold_metrics.append(compute_metrics(y_dev[f_mask], oof_p[f_mask]))

            fold_df = pd.DataFrame(fold_metrics)
            holdout_m = compute_metrics(y_test[test_mask], test_p[test_mask])

            row = {
                "experiment": "Exp2_Window_Ablation",
                "window": window_label,
                "model": model_name,
                "n_features": len(FEATURE_COLS),
                "n_dev": int(dev_mask.sum()),
                "n_holdout": int(test_mask.sum()),
            }
            for metric_name in ("roc_auc", "pr_auc", "f1", "precision", "recall", "balanced_accuracy", "brier_score"):
                row[f"loyo_mean_{metric_name}"] = round(float(fold_df[metric_name].mean()), 6)
                row[f"loyo_std_{metric_name}"] = round(float(fold_df[metric_name].std(ddof=1)), 6)
                row[f"holdout_{metric_name}"] = round(float(holdout_m[metric_name]), 6)
            rows.append(row)

    cols_order = ["window", "model", "n_features", "n_dev", "n_holdout"] + [
        c for c in rows[0].keys() if c not in ("experiment", "window", "model", "n_features", "n_dev", "n_holdout")
    ]
    return pd.DataFrame(rows)[cols_order]


def _plot_figures(
    annual_res: dict[str, Any],
    exp2_df: pd.DataFrame,
    exp3_df: pd.DataFrame,
) -> None:
    """Generate clean, 300-DPI publication figures for Stages 2C & 2D."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    y_test = annual_res["test_df"]["target_erosion"].to_numpy()
    probs_map = annual_res["holdout_probs"]

    # 1. Side-by-side ROC & Precision-Recall Curves (Annual Holdout 2024-2025)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.8, 5.4), dpi=300)
    for model_name in MODEL_ORDER:
        prob = probs_map[model_name]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        ax_roc.plot(fpr, tpr, lw=2.2, color=MODEL_PALETTE[model_name], label=f"{model_name} (AUC = {auc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap_val = average_precision_score(y_test, prob)
        ax_pr.plot(rec, prec, lw=2.2, color=MODEL_PALETTE[model_name], label=f"{model_name} (PR-AUC = {ap_val:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Baseline")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves (2024–2025 Holdout)")
    ax_roc.legend(loc="lower right", frameon=True)

    ax_pr.axhline(y=float(y_test.mean()), color="k", linestyle="--", lw=1.2, alpha=0.6, label="No-Skill Baseline")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision–Recall Curves (2024–2025 Holdout)")
    ax_pr.legend(loc="lower left", frameon=True)

    fig.suptitle("Annual Dry-Season Holdout Discrimination Performance (2024–2025)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / "fig_roc_pr_curves_2024_2025.png", dpi=300)
    plt.close(fig)

    # 2. LOYO-CV Fold Stability (Boxplot + Stripplot of ROC-AUC across 2017-2022 folds)
    loyo_df = annual_res["loyo_folds_df"]
    fig, ax = plt.subplots(figsize=(7.4, 5.2), dpi=300)
    sns.boxplot(
        data=loyo_df,
        x="model",
        y="roc_auc",
        order=MODEL_ORDER,
        palette=MODEL_PALETTE,
        hue="model",
        legend=False,
        width=0.52,
        boxprops={"alpha": 0.65},
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=loyo_df,
        x="model",
        y="roc_auc",
        order=MODEL_ORDER,
        color="#222222",
        size=6,
        jitter=0.12,
        alpha=0.85,
        ax=ax,
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("LOYO-CV Fold ROC-AUC")
    ax.set_title("Temporal Stability Across LOYO-CV Folds (2017–2023)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_loyo_fold_stability.png", dpi=300)
    plt.close(fig)

    # 3. Probability Calibration Curves (Annual Holdout 2024-2025)
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=300)
    for model_name in MODEL_ORDER:
        prob = probs_map[model_name]
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_test, prob)
        ax.plot(
            mean_pred, frac_pos, marker="o", lw=2.0,
            color=MODEL_PALETTE[model_name],
            label=f"{model_name} (Brier = {brier:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Perfectly Calibrated")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Erosion Fraction")
    ax.set_title("Probability Calibration Reliability Curves (2024–2025 Holdout)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_calibration_curves.png", dpi=300)
    plt.close(fig)

    # 4. Experiment 2: Window Ablation Comparison
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    sns.barplot(
        data=exp2_df,
        x="window",
        y="holdout_roc_auc",
        hue="model",
        hue_order=MODEL_ORDER,
        palette=MODEL_PALETTE,
        ax=ax,
    )
    ax.set_ylim(max(0.5, float(exp2_df["holdout_roc_auc"].min()) - 0.05), 1.0)
    ax.set_xlabel("Temporal Analysis Window")
    ax.set_ylabel("Holdout ROC-AUC (year_t >= 2023)")
    ax.set_title("Experiment 2: Annual Dry-Season vs. 45-Day Semi-Annual Windows")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(title="Model", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp2_window_ablation.png", dpi=300)
    plt.close(fig)

    # 5. Experiment 3: CHIRPS Rainfall Ablation
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=300)
    ann_exp3 = exp3_df.loc[exp3_df["dataset_scope"] == "Annual"]
    sns.barplot(
        data=ann_exp3,
        x="model",
        y="holdout_roc_auc",
        hue="feature_set",
        order=MODEL_ORDER,
        ax=ax,
    )
    ax.set_ylim(max(0.5, float(ann_exp3["holdout_roc_auc"].min()) - 0.05), 1.0)
    ax.set_xlabel("Model")
    ax.set_ylabel("Annual Holdout ROC-AUC (2024–2025)")
    ax.set_title("Experiment 3: Impact of CHIRPS Multi-Scale Rainfall Covariates")
    ax.legend(title="Feature Set", loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp3_rainfall_ablation.png", dpi=300)
    plt.close(fig)


def main(n_iter: int = 20) -> None:
    ensure_pipeline_dirs()
    annual_df = load_dataset("annual_ml_dataset.csv")
    semi_df = load_dataset("semiannual_ml_dataset.csv")
    print(f"Loaded Annual ({len(annual_df)} rows) and Semi-Annual ({len(semi_df)} rows) datasets.", flush=True)

    # -------------------------------------------------------------------------
    # Experiment 1: Annual Dry-Season Four-Model Benchmark
    # -------------------------------------------------------------------------
    print("\n=== Experiment 1: Annual Dry-Season Benchmark (LOYO-CV <=2022 + Holdout >=2023) ===", flush=True)
    annual_res = run_cv_and_holdout(
        experiment_label="Exp1_Annual_Full",
        df=annual_df,
        feature_cols=FEATURE_COLS,
        n_iter=n_iter,
    )
    exp1_df = annual_res["summary_df"].sort_values("holdout_roc_auc", ascending=False).reset_index(drop=True)
    exp1_df.to_csv(TABLES_DIR / "exp1_model_benchmark.csv", index=False)
    annual_res["loyo_folds_df"].to_csv(TABLES_DIR / "exp1_annual_loyo_folds.csv", index=False)

    for m_name, model in annual_res["fitted_models"].items():
        joblib.dump(model, MODELS_DIR / f"{m_name.lower()}_annual.joblib")

    # -------------------------------------------------------------------------
    # Experiment 2: Temporal Window Ablation (Annual vs. 45-Day Semi-Annual)
    # -------------------------------------------------------------------------
    print("\n=== Experiment 2: 45-Day Semi-Annual Pipeline & Window Ablation ===", flush=True)
    semi_res = run_cv_and_holdout(
        experiment_label="Exp2_SemiAnnual_Full",
        df=semi_df,
        feature_cols=FEATURE_COLS,
        n_iter=n_iter,
    )
    for m_name, model in semi_res["fitted_models"].items():
        joblib.dump(model, MODELS_DIR / f"{m_name.lower()}_semiannual.joblib")

    exp2_df = _build_window_ablation_table(annual_res=annual_res, semi_res=semi_res)
    exp2_df.to_csv(TABLES_DIR / "exp2_window_ablation.csv", index=False)
    semi_res["loyo_folds_df"].to_csv(TABLES_DIR / "exp2_semiannual_loyo_folds.csv", index=False)

    # -------------------------------------------------------------------------
    # Experiment 3: CHIRPS Rainfall Covariate Ablation (With vs. Without)
    # -------------------------------------------------------------------------
    print("\n=== Experiment 3: CHIRPS Multi-Scale Rainfall Ablation ===", flush=True)
    annual_norain_res = run_cv_and_holdout(
        experiment_label="Exp3_Annual_NoRain",
        df=annual_df,
        feature_cols=NO_RAIN_FEATURE_COLS,
        n_iter=n_iter,
        fixed_params=annual_res["best_params"],
    )
    semi_norain_res = run_cv_and_holdout(
        experiment_label="Exp3_SemiAnnual_NoRain",
        df=semi_df,
        feature_cols=NO_RAIN_FEATURE_COLS,
        n_iter=n_iter,
        fixed_params=semi_res["best_params"],
    )

    exp3_parts = []
    for scope, w_df, wo_df in [
        ("Annual", annual_res["summary_df"], annual_norain_res["summary_df"]),
        ("SemiAnnual", semi_res["summary_df"], semi_norain_res["summary_df"]),
    ]:
        w = w_df.copy()
        w.insert(0, "dataset_scope", scope)
        w.insert(1, "feature_set", "With_CHIRPS_Rainfall")
        wo = wo_df.copy()
        wo.insert(0, "dataset_scope", scope)
        wo.insert(1, "feature_set", "Without_CHIRPS_Rainfall")
        exp3_parts.extend([w, wo])

    exp3_df = pd.concat(exp3_parts, ignore_index=True)
    exp3_df.to_csv(TABLES_DIR / "exp3_rainfall_ablation.csv", index=False)

    # -------------------------------------------------------------------------
    # Save Tuned Hyperparameters & Best Model Selection Metadata
    # -------------------------------------------------------------------------
    best_row = exp1_df.iloc[0]
    best_model_name = str(best_row["model"])
    metadata = {
        "best_annual_model": best_model_name,
        "selection_criterion": "holdout_roc_auc",
        "best_annual_metrics": {
            k: (float(v) if isinstance(v, (int, float, np.number)) else v)
            for k, v in best_row.items()
        },
        "feature_cols": FEATURE_COLS,
        "no_rain_feature_cols": NO_RAIN_FEATURE_COLS,
        "annual_best_params": annual_res["best_params"],
        "semiannual_best_params": semi_res["best_params"],
    }
    with open(MODELS_DIR / "feature_cols.json", "w", encoding="utf-8") as f:
        json.dump(
            {"feature_cols": FEATURE_COLS, "no_rain_feature_cols": NO_RAIN_FEATURE_COLS},
            f,
            indent=2,
        )
    with open(MODELS_DIR / "best_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(TABLES_DIR / "tuned_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "annual_with_rain": annual_res["best_params"],
                "semiannual_with_rain": semi_res["best_params"],
                "annual_no_rain": annual_norain_res["best_params"],
                "semiannual_no_rain": semi_norain_res["best_params"],
            },
            f,
            indent=2,
        )

    _plot_figures(annual_res=annual_res, exp2_df=exp2_df, exp3_df=exp3_df)

    print(
        f"\nStage 2C/2D complete. Best Annual model: {best_model_name} "
        f"(Holdout ROC-AUC = {best_row['holdout_roc_auc']:.4f}, "
        f"LOYO Mean ROC-AUC = {best_row['loyo_mean_roc_auc']:.4f} +/- {best_row['loyo_std_roc_auc']:.4f}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
