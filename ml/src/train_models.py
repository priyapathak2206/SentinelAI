"""Model training and validation comparison pipeline for SentinelAI.

Loads the preprocessed NSL-KDD training and testing datasets, verifies feature
alignment with the saved preprocessing pipeline and absence of NaN/Inf values,
creates a stratified 80/20 train/validation split strictly from training data,
trains Logistic Regression, Decision Tree, Random Forest, and XGBoost, compares
validation performance, saves trained models and metadata, and exports charts,
CSV/JSON comparison tables, and a training report.

Note: KDDTest+ (test_processed.npz) is checked only for structural alignment
and is NEVER used for training, hyperparameter tuning, or validation selection.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

# Relative paths from project root
REL_TRAIN_PROCESSED = Path("ml/data/processed/train_processed.npz")
REL_TEST_PROCESSED = Path("ml/data/processed/test_processed.npz")
REL_FEATURE_NAMES = Path("ml/data/processed/feature_names.json")
REL_PREPROC_PIPELINE = Path("ml/models/preprocessing_pipeline.joblib")
REL_PREPROC_METADATA = Path("ml/models/preprocessing_metadata.json")

REL_MODELS_DIR = Path("ml/models")
REL_MODEL_METADATA = REL_MODELS_DIR / "model_metadata.json"

REL_TRAINING_DOCS_DIR = Path("docs/training")
REL_PLOTS_DIR = REL_TRAINING_DOCS_DIR / "plots"
REL_COMPARISON_CSV = REL_TRAINING_DOCS_DIR / "model_comparison.csv"
REL_COMPARISON_JSON = REL_TRAINING_DOCS_DIR / "model_comparison.json"
REL_TRAINING_REPORT = REL_TRAINING_DOCS_DIR / "training_report.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sentinelai.training")


@dataclass(frozen=True)
class TrainingConfig:
    """Resolved project paths for Phase 6 model training."""

    project_root: Path
    train_processed_path: Path
    test_processed_path: Path
    feature_names_path: Path
    preproc_pipeline_path: Path
    preproc_metadata_path: Path
    models_dir: Path
    model_metadata_path: Path
    training_docs_dir: Path
    plots_dir: Path
    comparison_csv_path: Path
    comparison_json_path: Path
    training_report_path: Path

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> TrainingConfig:
        """Build path configuration anchored at the SentinelAI project root."""
        root = (
            project_root
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        return cls(
            project_root=root,
            train_processed_path=root / REL_TRAIN_PROCESSED,
            test_processed_path=root / REL_TEST_PROCESSED,
            feature_names_path=root / REL_FEATURE_NAMES,
            preproc_pipeline_path=root / REL_PREPROC_PIPELINE,
            preproc_metadata_path=root / REL_PREPROC_METADATA,
            models_dir=root / REL_MODELS_DIR,
            model_metadata_path=root / REL_MODEL_METADATA,
            training_docs_dir=root / REL_TRAINING_DOCS_DIR,
            plots_dir=root / REL_PLOTS_DIR,
            comparison_csv_path=root / REL_COMPARISON_CSV,
            comparison_json_path=root / REL_COMPARISON_JSON,
            training_report_path=root / REL_TRAINING_REPORT,
        )


def load_and_validate_inputs(
    config: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Load processed datasets and verify alignment, finite values, and pipeline order."""
    required_paths = [
        config.train_processed_path,
        config.test_processed_path,
        config.feature_names_path,
        config.preproc_pipeline_path,
        config.preproc_metadata_path,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required input artifact not found: '{path}'")

    with np.load(config.train_processed_path) as tr:
        if "X" not in tr or "y" not in tr:
            raise ValueError("train_processed.npz must contain 'X' and 'y' arrays.")
        X_train_full = np.asarray(tr["X"], dtype=np.float64)
        y_train_full = np.asarray(tr["y"], dtype=np.int64)

    # Load test_processed.npz ONLY for structural verification (never used in training/validation)
    with np.load(config.test_processed_path) as te:
        if "X" not in te or "y" not in te:
            raise ValueError("test_processed.npz must contain 'X' and 'y' arrays.")
        X_test_holdout = np.asarray(te["X"], dtype=np.float64)
        y_test_holdout = np.asarray(te["y"], dtype=np.int64)

    with config.feature_names_path.open("r", encoding="utf-8") as f:
        feature_names: list[str] = json.load(f)

    with config.preproc_metadata_path.open("r", encoding="utf-8") as f:
        preproc_metadata: dict[str, Any] = json.load(f)

    pipeline = joblib.load(config.preproc_pipeline_path)
    pipeline_feature_names = [str(name) for name in pipeline.get_feature_names_out()]

    if feature_names != pipeline_feature_names:
        raise ValueError(
            "Feature order mismatch between feature_names.json and preprocessing_pipeline.joblib."
        )

    expected_features = len(feature_names)
    if X_train_full.shape[1] != expected_features or X_test_holdout.shape[1] != expected_features:
        raise ValueError(
            f"Feature count mismatch: train={X_train_full.shape[1]}, "
            f"test={X_test_holdout.shape[1]}, expected={expected_features}."
        )

    # Check for NaN and infinite values prior to training
    for arr_name, arr in [
        ("X_train", X_train_full),
        ("y_train", y_train_full),
        ("X_test_holdout", X_test_holdout),
        ("y_test_holdout", y_test_holdout),
    ]:
        if np.isnan(arr).any():
            raise ValueError(f"Array '{arr_name}' contains NaN values.")
        if np.isinf(arr).any():
            raise ValueError(f"Array '{arr_name}' contains infinite values.")

    if set(np.unique(y_train_full).tolist()) != {0, 1}:
        raise ValueError("y_train must contain binary labels {0, 1}.")
    if set(np.unique(y_test_holdout).tolist()) != {0, 1}:
        raise ValueError("y_test_holdout must contain binary labels {0, 1}.")

    validation_checks = {
        "train_shape": [int(X_train_full.shape[0]), int(X_train_full.shape[1])],
        "test_holdout_shape_verified": [
            int(X_test_holdout.shape[0]),
            int(X_test_holdout.shape[1]),
        ],
        "feature_order_matches_pipeline": True,
        "nan_values_found": False,
        "infinite_values_found": False,
        "kdd_test_used_for_training_or_validation": False,
    }

    logger.info(
        "Validated inputs: X_train=%s, X_test_holdout=%s (reserved, untouched for Phase 6), features=%d",
        X_train_full.shape,
        X_test_holdout.shape,
        expected_features,
    )
    return X_train_full, y_train_full, feature_names, {
        "preproc_metadata": preproc_metadata,
        "input_validation": validation_checks,
    }


def build_models(scale_pos_weight: float) -> dict[str, tuple[str, Any, str]]:
    """Create the four candidate binary classifiers with reproducible, 16GB-safe configs.

    Returns a mapping: model_key -> (display_name, estimator, save_format).
    """
    return {
        "logistic_regression": (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=RANDOM_STATE,
            ),
            "joblib",
        ),
        "decision_tree": (
            "Decision Tree",
            DecisionTreeClassifier(
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "joblib",
        ),
        "random_forest": (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=25,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "joblib",
        ),
        "xgboost": (
            "XGBoost",
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "xgboost_json",
        ),
    }


def save_trained_model(
    model_key: str,
    estimator: Any,
    save_format: str,
    models_dir: Path,
) -> Path:
    """Persist a trained estimator using Joblib or native XGBoost JSON format."""
    models_dir.mkdir(parents=True, exist_ok=True)
    if save_format == "xgboost_json":
        out_path = models_dir / f"{model_key}.json"
        estimator.save_model(out_path)
    elif save_format == "joblib":
        out_path = models_dir / f"{model_key}.joblib"
        joblib.dump(estimator, out_path)
    else:
        raise ValueError(f"Unsupported save format '{save_format}'.")
    return out_path


def evaluate_model_on_validation(
    model_key: str,
    display_name: str,
    estimator: Any,
    save_format: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_dir: Path,
) -> dict[str, Any]:
    """Fit a model on the training fold, evaluate on validation, and save the model."""
    logger.info("Training %s...", display_name)
    t0 = time.perf_counter()
    estimator.fit(X_tr, y_tr)
    train_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = estimator.predict(X_val)
    predict_seconds = time.perf_counter() - t1

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y_val, y_pred))
    prec = float(precision_score(y_val, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_val, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_val, y_pred, pos_label=1, zero_division=0))

    saved_path = save_trained_model(model_key, estimator, save_format, models_dir)
    rel_saved_path = (REL_MODELS_DIR / saved_path.name).as_posix()

    logger.info(
        "%s | Val Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | Train=%.2fs | Pred=%.4fs",
        display_name,
        acc,
        prec,
        rec,
        f1,
        train_seconds,
        predict_seconds,
    )

    return {
        "model_key": model_key,
        "model_name": display_name,
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "training_time_sec": round(train_seconds, 4),
        "prediction_time_sec": round(predict_seconds, 4),
        "confusion_matrix": {
            "labels": ["normal (0)", "attack (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "saved_model_path": rel_saved_path,
        "save_format": save_format,
        "hyperparameters": _serialize_params(estimator.get_params()),
    }


def _serialize_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert estimator parameters into JSON-serializable primitives."""
    serialized: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            serialized[k] = v
        else:
            serialized[k] = str(v)
    return serialized


def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best validation model primarily by F1-score, then recall and precision."""
    ranked = sorted(
        results,
        key=lambda r: (r["f1_score"], r["recall"], r["precision"]),
        reverse=True,
    )
    best = ranked[0]
    return {
        "selection_criterion": "Primary: Validation F1-score (Attack=1); Secondary: Attack Recall and Precision",
        "best_model_key": best["model_key"],
        "best_model_name": best["model_name"],
        "best_model_path": best["saved_model_path"],
        "f1_score": best["f1_score"],
        "recall": best["recall"],
        "precision": best["precision"],
        "accuracy": best["accuracy"],
        "ranking_order": [r["model_name"] for r in ranked],
    }


def plot_confusion_matrices(results: list[dict[str, Any]], output_path: Path) -> None:
    """Plot a 2x2 grid of validation confusion matrices for all trained models."""
    sns.set_theme(style="white", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes_flat = axes.flatten()

    for ax, res in zip(axes_flat, results):
        cm = np.array(res["confusion_matrix"]["matrix"], dtype=np.int64)
        row_sums = cm.sum(axis=1, keepdims=True)
        pcts = np.divide(
            cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
        ) * 100.0

        annot = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{cm[i, j]:,}\n({pcts[i, j]:.2f}%)"

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Normal (0)", "Attack (1)"],
            yticklabels=["Normal (0)", "Attack (1)"],
            linewidths=0.8,
            linecolor="#cccccc",
            ax=ax,
        )
        ax.set_title(
            f"{res['model_name']}\nF1={res['f1_score']:.4f} | Prec={res['precision']:.4f} | Rec={res['recall']:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle(
        "Validation Confusion Matrices (20% Stratified Split of KDDTrain+)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(results: list[dict[str, Any]], output_path: Path) -> None:
    """Plot Accuracy, Precision, Recall, and F1-score comparison across models."""
    sns.set_theme(style="whitegrid", context="notebook")
    rows = []
    for res in results:
        for metric_key, metric_label in [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1_score", "F1-Score"),
        ]:
            rows.append(
                {
                    "Model": res["model_name"],
                    "Metric": metric_label,
                    "Score": res[metric_key],
                }
            )
    df_plot = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=df_plot,
        x="Model",
        y="Score",
        hue="Metric",
        palette="viridis",
        ax=ax,
    )
    min_score = float(df_plot["Score"].min())
    y_low = max(0.0, round(min_score - 0.04, 2))
    ax.set_ylim(y_low, 1.015)
    ax.set_title(
        "Validation Performance Comparison Across Models",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Validation Score")
    ax.legend(title="Metric", loc="lower right")

    for patch in ax.patches:
        h = patch.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.4f}",
                (patch.get_x() + patch.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
                xytext=(0, 3),
                textcoords="offset points",
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_timing_comparison(results: list[dict[str, Any]], output_path: Path) -> None:
    """Plot training time and validation prediction time side by side."""
    sns.set_theme(style="whitegrid", context="notebook")
    df_time = pd.DataFrame(
        [
            {
                "Model": r["model_name"],
                "Training Time (s)": r["training_time_sec"],
                "Prediction Time (s)": r["prediction_time_sec"],
            }
            for r in results
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, col, color in [
        (axes[0], "Training Time (s)", "#2c7fb8"),
        (axes[1], "Prediction Time (s)", "#f03b20"),
    ]:
        bars = ax.bar(df_time["Model"], df_time[col], color=color, edgecolor="#333333")
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel("Seconds")
        ax.set_ylim(0, max(df_time[col].max() * 1.2, 0.01))
        ax.tick_params(axis="x", rotation=15)
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.4f}s" if "Prediction" in col else f"{val:.2f}s",
                (bar.get_x() + bar.get_width() / 2.0, val),
                ha="center",
                va="bottom",
                fontsize=9,
                xytext=(0, 3),
                textcoords="offset points",
            )

    fig.suptitle(
        "Model Training & Validation Prediction Latency Comparison",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def format_training_report(summary: dict[str, Any]) -> str:
    """Render a detailed, human-readable training and validation report."""
    lines: list[str] = []
    sep = "=" * 84
    sub_sep = "-" * 84

    lines.append(sep)
    lines.append("SENTINELAI - MODEL TRAINING & VALIDATION COMPARISON REPORT (PHASE 6)")
    lines.append(sep)
    lines.append(f"Generated (UTC): {summary['generated_at_utc']}")
    lines.append(f"Random State:    {summary['training_config']['random_state']}")
    lines.append("")

    # 1. Split & Leakage Confirmation
    split = summary["split_summary"]
    lines.append("1. DATA SPLIT & LEAKAGE PREVENTION")
    lines.append(sub_sep)
    lines.append(
        f"Source Dataset:      {summary['sources']['train_processed']} "
        f"({split['full_train_rows']:,} rows x {split['feature_count']} features)"
    )
    lines.append(
        f"Training Split (80%):   {split['train_split_rows']:,} rows | "
        f"Normal (0)={split['train_split_normal_0']:,}, Attack (1)={split['train_split_attack_1']:,}"
    )
    lines.append(
        f"Validation Split (20%): {split['val_split_rows']:,} rows | "
        f"Normal (0)={split['val_split_normal_0']:,}, Attack (1)={split['val_split_attack_1']:,}"
    )
    lines.append(
        f"Class Imbalance Handling: class_weight='balanced' (sklearn models); "
        f"scale_pos_weight={summary['training_config']['xgb_scale_pos_weight']:.6f} "
        f"(computed strictly on 80% training fold)"
    )
    lines.append(
        f"KDDTest+ Holdout Policy:  Untouched for training, validation, and model selection "
        f"(verified shape={summary['input_validation']['test_holdout_shape_verified']})"
    )
    lines.append("")

    # 2. Validation Comparison Table
    lines.append("2. VALIDATION PERFORMANCE COMPARISON")
    lines.append(sub_sep)
    lines.append(
        f"  {'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Train(s)':>10} {'Pred(s)':>10}"
    )
    lines.append(f"  {'-' * 82}")
    for r in summary["results"]:
        lines.append(
            f"  {r['model_name']:<22} "
            f"{r['accuracy']:>10.6f} "
            f"{r['precision']:>10.6f} "
            f"{r['recall']:>10.6f} "
            f"{r['f1_score']:>10.6f} "
            f"{r['training_time_sec']:>10.4f} "
            f"{r['prediction_time_sec']:>10.4f}"
        )
    lines.append("")

    # 3. Confusion Matrices
    lines.append("3. VALIDATION CONFUSION MATRICES (TN, FP, FN, TP)")
    lines.append(sub_sep)
    for r in summary["results"]:
        cm = r["confusion_matrix"]
        lines.append(
            f"  {r['model_name']:<22} -> TN={cm['tn']:,} | FP={cm['fp']:,} | FN={cm['fn']:,} | TP={cm['tp']:,}"
        )
    lines.append("")

    # 4. Best Model Selection
    best = summary["best_validation_model"]
    lines.append("4. BEST VALIDATION MODEL SELECTION")
    lines.append(sub_sep)
    lines.append(f"Selection Criterion: {best['selection_criterion']}")
    lines.append(f"Best Model:          {best['best_model_name']} ({best['best_model_path']})")
    lines.append(
        f"Validation Scores:   F1={best['f1_score']:.6f} | Recall={best['recall']:.6f} | "
        f"Precision={best['precision']:.6f} | Accuracy={best['accuracy']:.6f}"
    )
    lines.append(f"Ranking Order:       {' > '.join(best['ranking_order'])}")
    lines.append("")

    # 5. Generated Artifacts
    lines.append("5. SAVED MODELS & REPORT ARTIFACTS")
    lines.append(sub_sep)
    for r in summary["results"]:
        lines.append(
            f"  - Model ({r['model_name']}): {r['saved_model_path']} [{r['save_format']}]"
        )
    for name, rel_p in summary["artifacts"].items():
        lines.append(f"  - {name}: {rel_p}")
    lines.append("")

    return "\n".join(lines)


def run_training(project_root: Path | None = None) -> dict[str, Any]:
    """Execute Phase 6 model training and validation comparison end-to-end."""
    config = TrainingConfig.from_project_root(project_root)
    X_train_full, y_train_full, feature_names, context = load_and_validate_inputs(config)

    # Stratified 80/20 split strictly from KDDTrain+
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )

    tr_neg = int((y_tr == 0).sum())
    tr_pos = int((y_tr == 1).sum())
    val_neg = int((y_val == 0).sum())
    val_pos = int((y_val == 1).sum())
    scale_pos_weight = float(tr_neg / tr_pos)

    logger.info(
        "Stratified 80/20 split: train=%d (0=%d, 1=%d), val=%d (0=%d, 1=%d), scale_pos_weight=%.6f",
        len(y_tr),
        tr_neg,
        tr_pos,
        len(y_val),
        val_neg,
        val_pos,
        scale_pos_weight,
    )

    models = build_models(scale_pos_weight=scale_pos_weight)
    results: list[dict[str, Any]] = []

    for model_key, (display_name, estimator, save_format) in models.items():
        res = evaluate_model_on_validation(
            model_key=model_key,
            display_name=display_name,
            estimator=estimator,
            save_format=save_format,
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            y_val=y_val,
            models_dir=config.models_dir,
        )
        results.append(res)

    best_model_info = select_best_model(results)

    # Export comparison CSV
    config.training_docs_dir.mkdir(parents=True, exist_ok=True)
    config.plots_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = [
        {
            "model_key": r["model_key"],
            "model_name": r["model_name"],
            "accuracy": r["accuracy"],
            "precision": r["precision"],
            "recall": r["recall"],
            "f1_score": r["f1_score"],
            "tn": r["confusion_matrix"]["tn"],
            "fp": r["confusion_matrix"]["fp"],
            "fn": r["confusion_matrix"]["fn"],
            "tp": r["confusion_matrix"]["tp"],
            "training_time_sec": r["training_time_sec"],
            "prediction_time_sec": r["prediction_time_sec"],
            "saved_model_path": r["saved_model_path"],
            "save_format": r["save_format"],
        }
        for r in results
    ]
    pd.DataFrame(csv_rows).to_csv(config.comparison_csv_path, index=False)
    logger.info("Saved comparison CSV: %s", REL_COMPARISON_CSV.as_posix())

    # Generate plots
    cm_plot_path = config.plots_dir / "validation_confusion_matrices.png"
    metrics_plot_path = config.plots_dir / "model_comparison_metrics.png"
    timing_plot_path = config.plots_dir / "model_timing_comparison.png"

    plot_confusion_matrices(results, cm_plot_path)
    plot_metric_comparison(results, metrics_plot_path)
    plot_timing_comparison(results, timing_plot_path)
    logger.info("Saved training comparison plots under %s", REL_PLOTS_DIR.as_posix())

    summary: dict[str, Any] = {
        "project": "SentinelAI",
        "phase": "Phase 6 - Model Training & Validation Comparison",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "train_processed": REL_TRAIN_PROCESSED.as_posix(),
            "test_processed_holdout": REL_TEST_PROCESSED.as_posix(),
            "preprocessing_pipeline": REL_PREPROC_PIPELINE.as_posix(),
            "feature_names_json": REL_FEATURE_NAMES.as_posix(),
        },
        "input_validation": context["input_validation"],
        "split_summary": {
            "full_train_rows": int(len(y_train_full)),
            "feature_count": int(len(feature_names)),
            "train_split_rows": int(len(y_tr)),
            "train_split_normal_0": tr_neg,
            "train_split_attack_1": tr_pos,
            "val_split_rows": int(len(y_val)),
            "val_split_normal_0": val_neg,
            "val_split_attack_1": val_pos,
            "validation_fraction": VALIDATION_SIZE,
            "stratified": True,
        },
        "training_config": {
            "random_state": RANDOM_STATE,
            "target_mapping": {"normal": 0, "attack": 1},
            "class_imbalance_strategy": "balanced class_weight (sklearn) and train-fold scale_pos_weight (XGBoost)",
            "xgb_scale_pos_weight": round(scale_pos_weight, 6),
        },
        "results": results,
        "best_validation_model": best_model_info,
        "artifacts": {
            "model_comparison_csv": REL_COMPARISON_CSV.as_posix(),
            "model_comparison_json": REL_COMPARISON_JSON.as_posix(),
            "training_report": REL_TRAINING_REPORT.as_posix(),
            "model_metadata_json": REL_MODEL_METADATA.as_posix(),
            "confusion_matrix_plot": (REL_PLOTS_DIR / "validation_confusion_matrices.png").as_posix(),
            "metrics_comparison_plot": (REL_PLOTS_DIR / "model_comparison_metrics.png").as_posix(),
            "timing_comparison_plot": (REL_PLOTS_DIR / "model_timing_comparison.png").as_posix(),
        },
    }

    with config.comparison_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved comparison JSON: %s", REL_COMPARISON_JSON.as_posix())

    model_metadata: dict[str, Any] = {
        "project": "SentinelAI",
        "generated_at_utc": summary["generated_at_utc"],
        "preprocessing_pipeline_path": REL_PREPROC_PIPELINE.as_posix(),
        "preprocessing_metadata_path": REL_PREPROC_METADATA.as_posix(),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "target_mapping": {"normal": 0, "attack": 1},
        "training_config": summary["training_config"],
        "split_summary": summary["split_summary"],
        "best_validation_model": best_model_info,
        "models": {
            r["model_key"]: {
                "model_name": r["model_name"],
                "saved_model_path": r["saved_model_path"],
                "save_format": r["save_format"],
                "validation_metrics": {
                    "accuracy": r["accuracy"],
                    "precision": r["precision"],
                    "recall": r["recall"],
                    "f1_score": r["f1_score"],
                },
                "confusion_matrix": r["confusion_matrix"],
                "training_time_sec": r["training_time_sec"],
                "prediction_time_sec": r["prediction_time_sec"],
                "hyperparameters": r["hyperparameters"],
            }
            for r in results
        },
    }

    with config.model_metadata_path.open("w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)
    logger.info("Saved model metadata: %s", REL_MODEL_METADATA.as_posix())

    report_text = format_training_report(summary)
    with config.training_report_path.open("w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info("Saved training report: %s", REL_TRAINING_REPORT.as_posix())

    return summary


def main() -> int:
    """CLI entry point for SentinelAI Phase 6 model training."""
    try:
        run_training()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("Training failed: %s", exc)
        return 1
    logger.info("Model training and validation comparison completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
