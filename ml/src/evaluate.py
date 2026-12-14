"""Final holdout evaluation module for SentinelAI (Phase 7).

Loads the trained XGBoost model (ml/models/xgboost.json) and the untouched
preprocessed KDDTest+ dataset (ml/data/processed/test_processed.npz), verifies
feature dimensions and feature order against model_metadata.json, evaluates
KDDTest+ exactly once without retraining or threshold tuning, and exports the
confusion matrix plot, JSON summary, and final evaluation report under
docs/evaluation/.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

# Relative paths from project root
REL_MODEL_PATH = Path("ml/models/xgboost.json")
REL_MODEL_METADATA_PATH = Path("ml/models/model_metadata.json")
REL_FEATURE_NAMES_PATH = Path("ml/data/processed/feature_names.json")
REL_TEST_PROCESSED_PATH = Path("ml/data/processed/test_processed.npz")

REL_EVAL_DIR = Path("docs/evaluation")
REL_PLOTS_DIR = REL_EVAL_DIR / "plots"
REL_CONFUSION_PLOT_PATH = REL_PLOTS_DIR / "test_confusion_matrix.png"
REL_EVAL_REPORT_PATH = REL_EVAL_DIR / "evaluation_report.txt"
REL_EVAL_SUMMARY_PATH = REL_EVAL_DIR / "evaluation_summary.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sentinelai.evaluation")


@dataclass(frozen=True)
class EvaluationConfig:
    """Resolved project paths for Phase 7 final test evaluation."""

    project_root: Path
    model_path: Path
    model_metadata_path: Path
    feature_names_path: Path
    test_processed_path: Path
    eval_dir: Path
    plots_dir: Path
    confusion_plot_path: Path
    eval_report_path: Path
    eval_summary_path: Path

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> EvaluationConfig:
        """Build path configuration anchored at the SentinelAI project root."""
        root = (
            project_root
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        return cls(
            project_root=root,
            model_path=root / REL_MODEL_PATH,
            model_metadata_path=root / REL_MODEL_METADATA_PATH,
            feature_names_path=root / REL_FEATURE_NAMES_PATH,
            test_processed_path=root / REL_TEST_PROCESSED_PATH,
            eval_dir=root / REL_EVAL_DIR,
            plots_dir=root / REL_PLOTS_DIR,
            confusion_plot_path=root / REL_CONFUSION_PLOT_PATH,
            eval_report_path=root / REL_EVAL_REPORT_PATH,
            eval_summary_path=root / REL_EVAL_SUMMARY_PATH,
        )


def load_and_verify_artifacts(
    config: EvaluationConfig,
) -> tuple[XGBClassifier, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Load saved XGBoost model, metadata, and KDDTest+, and verify strict alignment."""
    for path in [
        config.model_path,
        config.model_metadata_path,
        config.feature_names_path,
        config.test_processed_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required artifact not found: '{path}'")

    with config.model_metadata_path.open("r", encoding="utf-8") as f:
        model_metadata: dict[str, Any] = json.load(f)

    with config.feature_names_path.open("r", encoding="utf-8") as f:
        processed_feature_names: list[str] = json.load(f)

    metadata_feature_names: list[str] = list(model_metadata["feature_names"])
    expected_feature_count = int(model_metadata["feature_count"])

    if metadata_feature_names != processed_feature_names:
        raise ValueError(
            "Feature order mismatch between model_metadata.json and feature_names.json."
        )
    if len(metadata_feature_names) != expected_feature_count:
        raise ValueError(
            f"Metadata feature_count ({expected_feature_count}) does not match "
            f"len(feature_names) ({len(metadata_feature_names)})."
        )

    with np.load(config.test_processed_path) as data:
        if "X" not in data or "y" not in data:
            raise ValueError("test_processed.npz must contain 'X' and 'y' arrays.")
        X_test = np.asarray(data["X"], dtype=np.float64)
        y_test = np.asarray(data["y"], dtype=np.int64)

    if X_test.ndim != 2 or X_test.shape[1] != expected_feature_count:
        raise ValueError(
            f"X_test feature dimension mismatch: got {X_test.shape}, "
            f"expected (*, {expected_feature_count})."
        )
    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError("Row count mismatch between X_test and y_test.")
    if np.isnan(X_test).any() or np.isinf(X_test).any():
        raise ValueError("X_test contains NaN or infinite values.")
    if np.isnan(y_test).any() or set(np.unique(y_test).tolist()) != {0, 1}:
        raise ValueError("y_test must contain finite binary labels {0, 1}.")

    model = XGBClassifier()
    model.load_model(config.model_path)

    if hasattr(model, "n_features_in_") and int(model.n_features_in_) != expected_feature_count:
        raise ValueError(
            f"Loaded XGBoost model expects {model.n_features_in_} features, "
            f"but metadata specifies {expected_feature_count}."
        )

    # Verify XGBoost booster feature names if embedded in JSON model
    booster_feature_names = model.get_booster().feature_names
    if booster_feature_names is not None and list(booster_feature_names) != metadata_feature_names:
        raise ValueError(
            "Booster feature names do not match model_metadata.json feature order."
        )

    logger.info(
        "Verified XGBoost model and KDDTest+: X_test=%s, features=%d",
        X_test.shape,
        expected_feature_count,
    )
    return model, X_test, y_test, metadata_feature_names, model_metadata


def compute_evaluation_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Compute exact test evaluation metrics from actual predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Cross-check derived rates against confusion matrix identities
    if not np.isclose(specificity + fpr, 1.0):
        raise ValueError("Specificity + FPR consistency check failed.")
    if not np.isclose(recall + fnr, 1.0):
        raise ValueError("Recall + FNR consistency check failed.")

    cls_report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal (0)", "Attack (1)"],
        output_dict=True,
        digits=6,
        zero_division=0,
    )
    cls_report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal (0)", "Attack (1)"],
        digits=6,
        zero_division=0,
    )

    metrics = {
        "accuracy": round(accuracy, 6),
        "attack_precision": round(precision, 6),
        "attack_recall": round(recall, 6),
        "attack_f1_score": round(f1, 6),
        "specificity": round(specificity, 6),
        "false_positive_rate": round(fpr, 6),
        "false_negative_rate": round(fnr, 6),
        "confusion_matrix": {
            "labels": ["Normal (0)", "Attack (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }
    return metrics, cls_report_dict, cls_report_text


def plot_test_confusion_matrix(
    metrics: dict[str, Any], output_path: Path
) -> None:
    """Plot and save the final KDDTest+ confusion matrix figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="notebook")

    cm = np.array(metrics["confusion_matrix"]["matrix"], dtype=np.int64)
    row_sums = cm.sum(axis=1, keepdims=True)
    pcts = np.divide(
        cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    ) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]:,}\n({pcts[i, j]:.2f}%)"

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Normal (0)", "Attack (1)"],
        yticklabels=["Normal (0)", "Attack (1)"],
        linewidths=1.0,
        linecolor="#bbbbbb",
        ax=ax,
    )
    ax.set_title(
        "XGBoost Final Holdout Evaluation — KDDTest+ Confusion Matrix\n"
        f"Acc={metrics['accuracy']:.4f} | Prec={metrics['attack_precision']:.4f} | "
        f"Rec={metrics['attack_recall']:.4f} | F1={metrics['attack_f1_score']:.4f}",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved test confusion matrix plot: %s", REL_CONFUSION_PLOT_PATH.as_posix())


def format_evaluation_report(
    summary: dict[str, Any], cls_report_text: str
) -> str:
    """Format the human-readable final KDDTest+ evaluation report."""
    m = summary["metrics"]
    cm = m["confusion_matrix"]
    val_ref = summary["validation_reference"]

    lines: list[str] = []
    sep = "=" * 84
    sub_sep = "-" * 84

    lines.append(sep)
    lines.append("SENTINELAI - FINAL HOLDOUT EVALUATION REPORT (PHASE 7)")
    lines.append(sep)
    lines.append(f"Generated (UTC): {summary['generated_at_utc']}")
    lines.append(f"Model Artifact:  {summary['sources']['model_path']}")
    lines.append(f"Test Dataset:    {summary['sources']['test_processed_path']}")
    lines.append("")

    # 1. Verification & Integrity
    lines.append("1. PRE-EVALUATION VERIFICATION & INTEGRITY POLICY")
    lines.append(sub_sep)
    v = summary["verification"]
    lines.append(f"Test Samples Evaluated:         {v['test_samples']:,}")
    lines.append(f"Feature Dimension & Order:      {v['feature_count']} features (aligned with model_metadata.json)")
    lines.append(f"Single-Pass Holdout Evaluation: {v['single_pass_evaluation']} (no retraining, no threshold tuning)")
    lines.append(f"Prediction Latency (KDDTest+):  {summary['prediction_time_sec']:.4f} seconds")
    lines.append("")

    # 2. Final Test Metrics
    lines.append("2. FINAL TEST METRICS (KDDTest+)")
    lines.append(sub_sep)
    lines.append(f"  Accuracy:            {m['accuracy']:.6f} ({m['accuracy'] * 100:.4f}%)")
    lines.append(f"  Attack Precision:    {m['attack_precision']:.6f} ({m['attack_precision'] * 100:.4f}%)")
    lines.append(f"  Attack Recall (TPR): {m['attack_recall']:.6f} ({m['attack_recall'] * 100:.4f}%)")
    lines.append(f"  Attack F1-Score:     {m['attack_f1_score']:.6f} ({m['attack_f1_score'] * 100:.4f}%)")
    lines.append(f"  Specificity (TNR):   {m['specificity']:.6f} ({m['specificity'] * 100:.4f}%)")
    lines.append(f"  False Positive Rate: {m['false_positive_rate']:.6f} ({m['false_positive_rate'] * 100:.4f}%)")
    lines.append(f"  False Negative Rate: {m['false_negative_rate']:.6f} ({m['false_negative_rate'] * 100:.4f}%)")
    lines.append("")

    # 3. Confusion Matrix
    lines.append("3. CONFUSION MATRIX (KDDTest+)")
    lines.append(sub_sep)
    lines.append(f"  True Negatives  (Normal -> Normal): {cm['tn']:,}")
    lines.append(f"  False Positives (Normal -> Attack): {cm['fp']:,}")
    lines.append(f"  False Negatives (Attack -> Normal): {cm['fn']:,}")
    lines.append(f"  True Positives  (Attack -> Attack): {cm['tp']:,}")
    lines.append("")

    # 4. Classification Report
    lines.append("4. CLASSIFICATION REPORT")
    lines.append(sub_sep)
    lines.append(cls_report_text.rstrip())
    lines.append("")

    # 5. Validation vs Test Generalization Gap
    lines.append("5. VALIDATION (KDDTrain+ 20% SPLIT) VS. FINAL TEST (KDDTest+) COMPARISON")
    lines.append(sub_sep)
    lines.append(
        f"  Validation (known attacks): Acc={val_ref['accuracy']:.6f}, Prec={val_ref['precision']:.6f}, "
        f"Rec={val_ref['recall']:.6f}, F1={val_ref['f1_score']:.6f}"
    )
    lines.append(
        f"  KDDTest+   (final holdout): Acc={m['accuracy']:.6f}, Prec={m['attack_precision']:.6f}, "
        f"Rec={m['attack_recall']:.6f}, F1={m['attack_f1_score']:.6f}"
    )
    lines.append("")

    # 6. Limitations
    lines.append("6. KNOWN LIMITATIONS & INTERPRETATION NOTES")
    lines.append(sub_sep)
    for idx, lim in enumerate(summary["limitations"], start=1):
        lines.append(f"  {idx}. {lim}")
    lines.append("")

    # 7. Generated Artifacts
    lines.append("7. GENERATED EVALUATION ARTIFACTS")
    lines.append(sub_sep)
    for k, path_str in summary["artifacts"].items():
        lines.append(f"  - {k}: {path_str}")
    lines.append("")

    return "\n".join(lines)


def run_evaluation(project_root: Path | None = None) -> dict[str, Any]:
    """Execute Phase 7 single-pass final evaluation on KDDTest+."""
    config = EvaluationConfig.from_project_root(project_root)

    model, X_test, y_test, feature_names, model_metadata = load_and_verify_artifacts(
        config
    )

    # Single-pass evaluation at the default decision boundary (no tuning)
    t0 = time.perf_counter()
    y_pred = np.asarray(model.predict(X_test), dtype=np.int64)
    prediction_time_sec = time.perf_counter() - t0

    metrics, cls_report_dict, cls_report_text = compute_evaluation_metrics(
        y_test, y_pred
    )

    config.eval_dir.mkdir(parents=True, exist_ok=True)
    plot_test_confusion_matrix(metrics, config.confusion_plot_path)

    limitations = [
        (
            "Unseen Attack Categories in KDDTest+: Prior EDA confirmed that KDDTest+ "
            "contains 17 attack types absent from KDDTrain+ (3,750 records, 16.63% of "
            "KDDTest+), including mscan, apache2, processtable, snmpguess, saint, and "
            "mailbomb. Supervised models trained only on KDDTrain+ have lower recall "
            "on novel attack distributions than on the in-distribution validation split."
        ),
        (
            "Age and Domain Shift of NSL-KDD: NSL-KDD is derived from the 1998/1999 "
            "DARPA/KDD Cup network captures and does not reflect modern encrypted "
            "protocols (e.g., TLS 1.3, QUIC, HTTP/3), cloud-native workloads, or "
            "contemporary attack techniques."
        ),
        (
            "Binary Classification Granularity: The evaluated model predicts Normal (0) "
            "versus Attack (1) without multi-class attack family classification (DoS, "
            "Probe, R2L, U2R)."
        ),
        (
            "Fixed Operating Threshold: Evaluation uses the default 0.50 probability "
            "threshold without test-set threshold optimization to preserve holdout integrity."
        ),
    ]

    val_best = model_metadata["best_validation_model"]

    summary: dict[str, Any] = {
        "project": "SentinelAI",
        "phase": "Phase 7 - Final Holdout Evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "model_path": REL_MODEL_PATH.as_posix(),
            "model_metadata_path": REL_MODEL_METADATA_PATH.as_posix(),
            "test_processed_path": REL_TEST_PROCESSED_PATH.as_posix(),
        },
        "verification": {
            "test_samples": int(X_test.shape[0]),
            "test_normal_0_count": int((y_test == 0).sum()),
            "test_attack_1_count": int((y_test == 1).sum()),
            "feature_count": len(feature_names),
            "feature_order_verified": True,
            "single_pass_evaluation": True,
            "model_retrained": False,
            "threshold_tuned_on_test": False,
        },
        "prediction_time_sec": round(prediction_time_sec, 4),
        "metrics": metrics,
        "classification_report": cls_report_dict,
        "validation_reference": {
            "accuracy": val_best["accuracy"],
            "precision": val_best["precision"],
            "recall": val_best["recall"],
            "f1_score": val_best["f1_score"],
        },
        "limitations": limitations,
        "artifacts": {
            "evaluation_report": REL_EVAL_REPORT_PATH.as_posix(),
            "evaluation_summary_json": REL_EVAL_SUMMARY_PATH.as_posix(),
            "confusion_matrix_plot": REL_CONFUSION_PLOT_PATH.as_posix(),
        },
    }

    with config.eval_summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved evaluation summary JSON: %s", REL_EVAL_SUMMARY_PATH.as_posix())

    report_text = format_evaluation_report(summary, cls_report_text)
    with config.eval_report_path.open("w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info("Saved evaluation report: %s", REL_EVAL_REPORT_PATH.as_posix())

    return summary


def main() -> int:
    """CLI entry point for SentinelAI Phase 7 final evaluation."""
    try:
        run_evaluation()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("Evaluation failed: %s", exc)
        return 1
    logger.info("Final holdout evaluation completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
