"""Exploratory Data Analysis (EDA) module for SentinelAI (NSL-KDD dataset).

Loads KDDTrain+ and KDDTest+ separately using the official 43-column schema,
computes descriptive and comparative statistics without modifying raw data or
leaking test information into training statistics, and exports plots, a human-
readable report, and a JSON summary under ``docs/eda/``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Official NSL-KDD 43-Column Schema
# ---------------------------------------------------------------------------

FEATURE_COLUMNS: list[str] = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

TARGET_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty_level"
ALL_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN, DIFFICULTY_COLUMN]

CATEGORICAL_FEATURES: list[str] = ["protocol_type", "service", "flag"]
NUMERICAL_FEATURES: list[str] = [
    col for col in FEATURE_COLUMNS if col not in CATEGORICAL_FEATURES
]

# Relative paths from project root
REL_TRAIN_PATH = Path("ml/data/raw/KDDTrain+.txt")
REL_TEST_PATH = Path("ml/data/raw/KDDTest+.txt")
REL_EDA_DIR = Path("docs/eda")
REL_PLOTS_DIR = REL_EDA_DIR / "plots"
REL_REPORT_PATH = REL_EDA_DIR / "eda_report.txt"
REL_SUMMARY_PATH = REL_EDA_DIR / "eda_summary.json"

SELECTED_NUMERIC_PLOT_FEATURES: list[str] = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "dst_host_srv_count",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sentinelai.eda")


@dataclass(frozen=True)
class EDAConfig:
    """Configuration for relative paths resolved against the project root."""

    project_root: Path
    train_path: Path
    test_path: Path
    eda_dir: Path
    plots_dir: Path
    report_path: Path
    summary_path: Path

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> EDAConfig:
        """Build configuration from the project root directory."""
        root = (
            project_root
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        return cls(
            project_root=root,
            train_path=root / REL_TRAIN_PATH,
            test_path=root / REL_TEST_PATH,
            eda_dir=root / REL_EDA_DIR,
            plots_dir=root / REL_PLOTS_DIR,
            report_path=root / REL_REPORT_PATH,
            summary_path=root / REL_SUMMARY_PATH,
        )


def load_nsl_kdd_dataset(file_path: Path, dataset_name: str) -> pd.DataFrame:
    """Load an NSL-KDD dataset file without modifying it and validate its schema."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"{dataset_name} dataset file not found at '{file_path}'."
        )
    if not file_path.is_file():
        raise ValueError(
            f"{dataset_name} path '{file_path}' exists but is not a regular file."
        )
    if file_path.stat().st_size == 0:
        raise ValueError(f"{dataset_name} dataset file '{file_path}' is empty.")

    try:
        df = pd.read_csv(file_path, header=None)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"{dataset_name} dataset file '{file_path}' contains no parseable data."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read {dataset_name} dataset from '{file_path}': {exc}"
        ) from exc

    if df.shape[1] != len(ALL_COLUMNS):
        raise ValueError(
            f"{dataset_name} expected {len(ALL_COLUMNS)} columns, "
            f"but found {df.shape[1]}."
        )

    df.columns = ALL_COLUMNS

    # Normalize string columns cleanly without mutating raw files on disk
    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        df[col] = df[col].astype(str).str.strip()

    # Validate numerical features and difficulty_level
    for col in NUMERICAL_FEATURES + [DIFFICULTY_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    logger.info(
        "Loaded %s dataset: %d rows x %d columns",
        dataset_name,
        df.shape[0],
        df.shape[1],
    )
    return df


def analyze_single_dataset(df: pd.DataFrame, dataset_name: str) -> dict[str, Any]:
    """Compute structural, missingness, duplicate, label, and feature statistics."""
    rows, cols = df.shape

    dtypes_map = {col: str(dtype) for col, dtype in df.dtypes.items()}
    missing_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(sum(missing_per_col.values()))

    exact_duplicates = int(df.duplicated().sum())
    feature_duplicates = int(df.duplicated(subset=FEATURE_COLUMNS).sum())

    is_normal = df[TARGET_COLUMN] == "normal"
    normal_count = int(is_normal.sum())
    attack_count = int((~is_normal).sum())

    binary_distribution = {
        "normal": {
            "count": normal_count,
            "percentage": round((normal_count / rows) * 100, 4) if rows else 0.0,
        },
        "attack": {
            "count": attack_count,
            "percentage": round((attack_count / rows) * 100, 4) if rows else 0.0,
        },
    }

    label_counts = df[TARGET_COLUMN].value_counts()
    label_distribution: dict[str, dict[str, Any]] = {}
    for label_name, count in label_counts.items():
        cnt = int(count)
        label_distribution[str(label_name)] = {
            "count": cnt,
            "percentage": round((cnt / rows) * 100, 4) if rows else 0.0,
            "binary_class": "normal" if label_name == "normal" else "attack",
        }

    attack_only_counts = df.loc[~is_normal, TARGET_COLUMN].value_counts()
    attack_distribution: dict[str, dict[str, Any]] = {}
    for attack_name, count in attack_only_counts.items():
        cnt = int(count)
        attack_distribution[str(attack_name)] = {
            "count": cnt,
            "percentage_of_dataset": round((cnt / rows) * 100, 4) if rows else 0.0,
            "percentage_of_attacks": (
                round((cnt / attack_count) * 100, 4) if attack_count else 0.0
            ),
        }

    categorical_stats: dict[str, dict[str, Any]] = {}
    for col in CATEGORICAL_FEATURES:
        vc = df[col].value_counts()
        categorical_stats[col] = {
            "unique_count": int(df[col].nunique(dropna=False)),
            "unique_values": sorted(df[col].unique().tolist()),
            "distribution": {
                str(k): {
                    "count": int(v),
                    "percentage": round((int(v) / rows) * 100, 4) if rows else 0.0,
                }
                for k, v in vc.items()
            },
        }

    # Compute numerical statistics strictly on the 38 numerical input features
    desc = df[NUMERICAL_FEATURES].describe().T
    numerical_stats: dict[str, dict[str, Any]] = {}
    zero_variance_features: list[str] = []

    for col in NUMERICAL_FEATURES:
        row_stats = desc.loc[col]
        std_val = float(row_stats["std"])
        if std_val == 0.0 or np.isclose(std_val, 0.0):
            zero_variance_features.append(col)
        zero_count = int((df[col] == 0).sum())
        numerical_stats[col] = {
            "count": int(row_stats["count"]),
            "mean": float(row_stats["mean"]),
            "std": std_val,
            "min": float(row_stats["min"]),
            "q25": float(row_stats["25%"]),
            "median": float(row_stats["50%"]),
            "q75": float(row_stats["75%"]),
            "max": float(row_stats["max"]),
            "zero_count": zero_count,
            "zero_percentage": round((zero_count / rows) * 100, 4) if rows else 0.0,
        }

    difficulty_stats = {
        "min": int(df[DIFFICULTY_COLUMN].min()),
        "max": int(df[DIFFICULTY_COLUMN].max()),
        "mean": round(float(df[DIFFICULTY_COLUMN].mean()), 4),
        "median": float(df[DIFFICULTY_COLUMN].median()),
        "note": "Metadata only; excluded from ML input features.",
    }

    return {
        "dataset_name": dataset_name,
        "dimensions": {"rows": rows, "columns": cols},
        "column_names": ALL_COLUMNS,
        "feature_groups": {
            "input_feature_count": len(FEATURE_COLUMNS),
            "numerical_feature_count": len(NUMERICAL_FEATURES),
            "categorical_feature_count": len(CATEGORICAL_FEATURES),
            "target_column": TARGET_COLUMN,
            "excluded_metadata_columns": [DIFFICULTY_COLUMN],
        },
        "dtypes": dtypes_map,
        "missing_values": {
            "total_missing": total_missing,
            "columns_with_missing": {
                k: v for k, v in missing_per_col.items() if v > 0
            },
            "per_column": missing_per_col,
        },
        "duplicates": {
            "exact_row_duplicates": exact_duplicates,
            "exact_row_duplicate_percentage": (
                round((exact_duplicates / rows) * 100, 4) if rows else 0.0
            ),
            "feature_only_duplicates": feature_duplicates,
            "feature_only_duplicate_percentage": (
                round((feature_duplicates / rows) * 100, 4) if rows else 0.0
            ),
        },
        "binary_distribution": binary_distribution,
        "label_distribution": label_distribution,
        "attack_category_distribution": attack_distribution,
        "unique_attack_categories_count": len(attack_distribution),
        "categorical_features": categorical_stats,
        "numerical_features": numerical_stats,
        "zero_variance_numerical_features": zero_variance_features,
        "difficulty_level_summary": difficulty_stats,
    }


def compare_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_stats: dict[str, Any],
    test_stats: dict[str, Any],
) -> dict[str, Any]:
    """Compare label and categorical distributions between train and test splits."""
    train_labels = set(train_df[TARGET_COLUMN].unique())
    test_labels = set(test_df[TARGET_COLUMN].unique())

    all_labels = sorted(train_labels | test_labels)
    train_rows = len(train_df)
    test_rows = len(test_df)

    train_vc = train_df[TARGET_COLUMN].value_counts()
    test_vc = test_df[TARGET_COLUMN].value_counts()

    label_comparison: dict[str, dict[str, Any]] = {}
    for lbl in all_labels:
        tr_cnt = int(train_vc.get(lbl, 0))
        te_cnt = int(test_vc.get(lbl, 0))
        label_comparison[lbl] = {
            "train_count": tr_cnt,
            "train_percentage": round((tr_cnt / train_rows) * 100, 4) if train_rows else 0.0,
            "test_count": te_cnt,
            "test_percentage": round((te_cnt / test_rows) * 100, 4) if test_rows else 0.0,
            "present_in": (
                "both"
                if lbl in train_labels and lbl in test_labels
                else ("train_only" if lbl in train_labels else "test_only")
            ),
        }

    unseen_test_labels = sorted(test_labels - train_labels)
    train_only_labels = sorted(train_labels - test_labels)

    unseen_test_label_records = int(
        test_df[TARGET_COLUMN].isin(unseen_test_labels).sum()
    )

    categorical_comparison: dict[str, dict[str, Any]] = {}
    for col in CATEGORICAL_FEATURES:
        tr_cats = set(train_stats["categorical_features"][col]["unique_values"])
        te_cats = set(test_stats["categorical_features"][col]["unique_values"])
        categorical_comparison[col] = {
            "train_unique_count": len(tr_cats),
            "test_unique_count": len(te_cats),
            "shared_categories": sorted(tr_cats & te_cats),
            "train_only_categories": sorted(tr_cats - te_cats),
            "test_only_categories": sorted(te_cats - tr_cats),
        }

    return {
        "binary_split_comparison": {
            "train": train_stats["binary_distribution"],
            "test": test_stats["binary_distribution"],
        },
        "total_unique_labels_combined": len(all_labels),
        "train_unique_labels": len(train_labels),
        "test_unique_labels": len(test_labels),
        "labels_only_in_train": train_only_labels,
        "labels_only_in_test_unseen_attacks": unseen_test_labels,
        "unseen_test_label_record_count": unseen_test_label_records,
        "unseen_test_label_record_percentage": (
            round((unseen_test_label_records / test_rows) * 100, 4)
            if test_rows
            else 0.0
        ),
        "label_comparison": label_comparison,
        "categorical_category_overlap": categorical_comparison,
    }


def _configure_plot_style() -> None:
    """Apply consistent Seaborn/Matplotlib styling for all exported figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.titleweight"] = "bold"


def plot_normal_vs_attack(
    train_stats: dict[str, Any],
    test_stats: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot Normal vs Attack record distribution separately for Train and Test."""
    records = [
        {
            "Dataset": "KDDTrain+",
            "Class": "Normal",
            "Count": train_stats["binary_distribution"]["normal"]["count"],
            "Percentage": train_stats["binary_distribution"]["normal"]["percentage"],
        },
        {
            "Dataset": "KDDTrain+",
            "Class": "Attack",
            "Count": train_stats["binary_distribution"]["attack"]["count"],
            "Percentage": train_stats["binary_distribution"]["attack"]["percentage"],
        },
        {
            "Dataset": "KDDTest+",
            "Class": "Normal",
            "Count": test_stats["binary_distribution"]["normal"]["count"],
            "Percentage": test_stats["binary_distribution"]["normal"]["percentage"],
        },
        {
            "Dataset": "KDDTest+",
            "Class": "Attack",
            "Count": test_stats["binary_distribution"]["attack"]["count"],
            "Percentage": test_stats["binary_distribution"]["attack"]["percentage"],
        },
    ]
    plot_df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    palette = {"Normal": "#2ca02c", "Attack": "#d62728"}

    for ax, ds_name in zip(axes, ["KDDTrain+", "KDDTest+"]):
        sub = plot_df[plot_df["Dataset"] == ds_name]
        sns.barplot(
            data=sub,
            x="Class",
            y="Count",
            hue="Class",
            palette=palette,
            legend=False,
            ax=ax,
        )
        total = int(sub["Count"].sum())
        ax.set_title(f"{ds_name} (n = {total:,})")
        ax.set_xlabel("Traffic Classification")
        ax.set_ylabel("Number of Records")
        ax.set_ylim(0, sub["Count"].max() * 1.18)

        for patch, (_, row) in zip(ax.patches, sub.iterrows()):
            ax.annotate(
                f"{int(row['Count']):,}\n({row['Percentage']:.2f}%)",
                (patch.get_x() + patch.get_width() / 2.0, patch.get_height()),
                ha="center",
                va="bottom",
                fontsize=9,
                xytext=(0, 4),
                textcoords="offset points",
            )

    fig.suptitle(
        "Normal vs. Attack Traffic Distribution (Train vs. Test)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_top_attack_categories(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 15,
) -> None:
    """Plot the top 15 individual attack categories in Train and Test."""
    train_attacks = train_df.loc[train_df[TARGET_COLUMN] != "normal", TARGET_COLUMN]
    test_attacks = test_df.loc[test_df[TARGET_COLUMN] != "normal", TARGET_COLUMN]

    top_train = train_attacks.value_counts().head(top_n)
    top_test = test_attacks.value_counts().head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    for ax, series, title, color in [
        (axes[0], top_train, f"KDDTrain+ Top {top_n} Attack Categories", "#c0392b"),
        (axes[1], top_test, f"KDDTest+ Top {top_n} Attack Categories", "#e67e22"),
    ]:
        plot_s = series.sort_values(ascending=True)
        bars = ax.barh(plot_s.index, plot_s.values, color=color, edgecolor="#333333", linewidth=0.5)
        ax.set_title(title)
        ax.set_xlabel("Record Count")
        ax.set_ylabel("Attack Category")
        ax.set_xlim(0, plot_s.max() * 1.18)
        for bar in bars:
            width = bar.get_width()
            ax.annotate(
                f"{int(width):,}",
                (width, bar.get_y() + bar.get_height() / 2.0),
                ha="left",
                va="center",
                fontsize=8.5,
                xytext=(4, 0),
                textcoords="offset points",
            )

    fig.suptitle(
        f"Top {top_n} Individual Attack Categories (Excluding Normal Traffic)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_protocol_distribution(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot protocol_type distribution across KDDTrain+ and KDDTest+."""
    train_proto = (
        train_df["protocol_type"]
        .value_counts(normalize=True)
        .mul(100)
        .rename("Percentage")
        .reset_index()
        .assign(Dataset="KDDTrain+")
    )
    test_proto = (
        test_df["protocol_type"]
        .value_counts(normalize=True)
        .mul(100)
        .rename("Percentage")
        .reset_index()
        .assign(Dataset="KDDTest+")
    )

    train_counts = train_df["protocol_type"].value_counts()
    test_counts = test_df["protocol_type"].value_counts()

    combined = pd.concat([train_proto, test_proto], ignore_index=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=combined,
        x="protocol_type",
        y="Percentage",
        hue="Dataset",
        palette={"KDDTrain+": "#1f77b4", "KDDTest+": "#ff7f0e"},
        ax=ax,
    )
    ax.set_title("Protocol Type Distribution (% of Dataset): KDDTrain+ vs. KDDTest+")
    ax.set_xlabel("Protocol Type")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, combined["Percentage"].max() * 1.18)

    for patch in ax.patches:
        height = patch.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.1f}%",
                (patch.get_x() + patch.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=8.5,
                xytext=(0, 3),
                textcoords="offset points",
            )

    subtitle = (
        f"Counts — Train: {dict(train_counts.items())} | "
        f"Test: {dict(test_counts.items())}"
    )
    ax.text(
        0.5,
        -0.16,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#444444",
    )

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_service_distribution(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 15,
) -> None:
    """Plot top network services in KDDTrain+ and KDDTest+."""
    top_train_services = train_df["service"].value_counts().head(top_n).sort_values()
    top_test_services = test_df["service"].value_counts().head(top_n).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    for ax, series, title, color in [
        (axes[0], top_train_services, f"KDDTrain+ Top {top_n} Services", "#2980b9"),
        (axes[1], top_test_services, f"KDDTest+ Top {top_n} Services", "#16a085"),
    ]:
        bars = ax.barh(series.index, series.values, color=color, edgecolor="#333333", linewidth=0.5)
        ax.set_title(title)
        ax.set_xlabel("Record Count")
        ax.set_ylabel("Network Service")
        ax.set_xlim(0, series.max() * 1.18)
        for bar in bars:
            width = bar.get_width()
            ax.annotate(
                f"{int(width):,}",
                (width, bar.get_y() + bar.get_height() / 2.0),
                ha="left",
                va="center",
                fontsize=8.5,
                xytext=(4, 0),
                textcoords="offset points",
            )

    fig.suptitle(
        f"Top {top_n} Network Service Distributions (Train vs. Test)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(
    train_df: pd.DataFrame,
    zero_variance_features: list[str],
    output_path: Path,
) -> None:
    """Plot Pearson correlation heatmap on Training numerical input features only."""
    valid_numeric = [
        col for col in NUMERICAL_FEATURES if col not in zero_variance_features
    ]
    corr_matrix = train_df[valid_numeric].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    excluded_note = (
        f" (Excluded zero-variance: {', '.join(zero_variance_features)})"
        if zero_variance_features
        else ""
    )
    ax.set_title(
        f"KDDTrain+ Numerical Feature Correlation Heatmap{excluded_note}",
        fontsize=13,
        pad=14,
    )
    ax.tick_params(axis="x", labelsize=8, rotation=90)
    ax.tick_params(axis="y", labelsize=8, rotation=0)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_numerical_distributions(
    train_df: pd.DataFrame,
    features: list[str],
    output_path: Path,
) -> None:
    """Plot log1p-transformed distributions of selected numerical features on KDDTrain+."""
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4.5 * n_rows))
    axes_flat = axes.flatten()

    train_binary = np.where(train_df[TARGET_COLUMN] == "normal", "Normal", "Attack")

    for idx, feat in enumerate(features):
        ax = axes_flat[idx]
        plot_frame = pd.DataFrame(
            {
                "log1p_value": np.log1p(train_df[feat].clip(lower=0)),
                "Class": train_binary,
            }
        )
        sns.histplot(
            data=plot_frame,
            x="log1p_value",
            hue="Class",
            bins=40,
            stat="density",
            common_norm=False,
            element="step",
            palette={"Normal": "#2ca02c", "Attack": "#d62728"},
            ax=ax,
        )
        ax.set_title(f"{feat} (log1p scale)")
        ax.set_xlabel(f"log1p({feat})")
        ax.set_ylabel("Density")

    for extra_idx in range(len(features), len(axes_flat)):
        axes_flat[extra_idx].set_visible(False)

    fig.suptitle(
        "Selected Numerical Feature Distributions in KDDTrain+ (Normal vs. Attack)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_stats: dict[str, Any],
    test_stats: dict[str, Any],
    plots_dir: Path,
) -> list[str]:
    """Generate and save all EDA charts, returning relative plot paths."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()

    plot_jobs = [
        (
            "normal_vs_attack_distribution.png",
            lambda p: plot_normal_vs_attack(train_stats, test_stats, p),
        ),
        (
            "top_15_attack_categories.png",
            lambda p: plot_top_attack_categories(train_df, test_df, p, top_n=15),
        ),
        (
            "protocol_distribution.png",
            lambda p: plot_protocol_distribution(train_df, test_df, p),
        ),
        (
            "service_distribution.png",
            lambda p: plot_service_distribution(train_df, test_df, p, top_n=15),
        ),
        (
            "numerical_correlation_heatmap.png",
            lambda p: plot_correlation_heatmap(
                train_df, train_stats["zero_variance_numerical_features"], p
            ),
        ),
        (
            "selected_numerical_distributions.png",
            lambda p: plot_numerical_distributions(
                train_df, SELECTED_NUMERIC_PLOT_FEATURES, p
            ),
        ),
    ]

    generated: list[str] = []
    for filename, fn in plot_jobs:
        out_path = plots_dir / filename
        fn(out_path)
        rel_str = (REL_PLOTS_DIR / filename).as_posix()
        generated.append(rel_str)
        logger.info("Saved plot: %s", rel_str)

    return generated


def format_eda_report(summary: dict[str, Any]) -> str:
    """Render a comprehensive, human-readable text report from computed EDA statistics."""
    train = summary["datasets"]["train"]
    test = summary["datasets"]["test"]
    comp = summary["train_vs_test_comparison"]

    lines: list[str] = []
    sep = "=" * 80
    sub_sep = "-" * 80

    lines.append(sep)
    lines.append("SENTINELAI - NSL-KDD EXPLORATORY DATA ANALYSIS (EDA) REPORT")
    lines.append(sep)
    lines.append(f"Generated (UTC): {summary['generated_at_utc']}")
    lines.append(f"Train Source:    {summary['sources']['train']}")
    lines.append(f"Test Source:     {summary['sources']['test']}")
    lines.append("")

    # 1. Dimensions & Schema
    lines.append("1. DATASET DIMENSIONS & SCHEMA")
    lines.append(sub_sep)
    lines.append(
        f"KDDTrain+: {train['dimensions']['rows']:,} rows x {train['dimensions']['columns']} columns"
    )
    lines.append(
        f"KDDTest+:  {test['dimensions']['rows']:,} rows x {test['dimensions']['columns']} columns"
    )
    lines.append(
        f"Schema:    {len(FEATURE_COLUMNS)} input features "
        f"({len(NUMERICAL_FEATURES)} numerical, {len(CATEGORICAL_FEATURES)} categorical), "
        f"1 target ('{TARGET_COLUMN}'), 1 metadata ('{DIFFICULTY_COLUMN}' - excluded from features)"
    )
    lines.append("")
    lines.append("Column Names & Data Types (KDDTrain+ / KDDTest+):")
    for idx, col in enumerate(ALL_COLUMNS, start=1):
        role = (
            "target"
            if col == TARGET_COLUMN
            else ("metadata (excluded)" if col == DIFFICULTY_COLUMN else ("categorical" if col in CATEGORICAL_FEATURES else "numerical"))
        )
        lines.append(
            f"  {idx:02d}. {col:<28} | role={role:<19} | train_dtype={train['dtypes'][col]:<8} | test_dtype={test['dtypes'][col]}"
        )
    lines.append("")

    # 2. Data Quality (Missing Values & Duplicates)
    lines.append("2. DATA QUALITY: MISSING VALUES & DUPLICATES")
    lines.append(sub_sep)
    lines.append(
        f"KDDTrain+ Missing Values: {train['missing_values']['total_missing']} | "
        f"Exact Duplicate Rows: {train['duplicates']['exact_row_duplicates']:,} "
        f"({train['duplicates']['exact_row_duplicate_percentage']:.4f}%) | "
        f"Feature-Only Duplicates: {train['duplicates']['feature_only_duplicates']:,}"
    )
    lines.append(
        f"KDDTest+  Missing Values: {test['missing_values']['total_missing']} | "
        f"Exact Duplicate Rows: {test['duplicates']['exact_row_duplicates']:,} "
        f"({test['duplicates']['exact_row_duplicate_percentage']:.4f}%) | "
        f"Feature-Only Duplicates: {test['duplicates']['feature_only_duplicates']:,}"
    )
    lines.append(
        f"Zero-Variance Numerical Features -> Train: {train['zero_variance_numerical_features']} | "
        f"Test: {test['zero_variance_numerical_features']}"
    )
    lines.append("")

    # 3. Normal vs Attack Distribution
    lines.append("3. NORMAL VS. ATTACK DISTRIBUTION")
    lines.append(sub_sep)
    for label, stats in [("KDDTrain+", train), ("KDDTest+", test)]:
        norm = stats["binary_distribution"]["normal"]
        atk = stats["binary_distribution"]["attack"]
        lines.append(
            f"{label}: Normal = {norm['count']:,} ({norm['percentage']:.2f}%) | "
            f"Attack = {atk['count']:,} ({atk['percentage']:.2f}%)"
        )
    lines.append("")

    # 4. Train vs Test Label Comparison & Individual Attack Categories
    lines.append("4. INDIVIDUAL ATTACK CATEGORIES & TRAIN VS. TEST LABEL COMPARISON")
    lines.append(sub_sep)
    lines.append(
        f"Unique Labels -> Combined: {comp['total_unique_labels_combined']} | "
        f"Train: {comp['train_unique_labels']} | Test: {comp['test_unique_labels']}"
    )
    lines.append(
        f"Labels only in Train ({len(comp['labels_only_in_train'])}): "
        f"{', '.join(comp['labels_only_in_train']) or 'None'}"
    )
    lines.append(
        f"Unseen Attack Labels only in Test ({len(comp['labels_only_in_test_unseen_attacks'])}): "
        f"{', '.join(comp['labels_only_in_test_unseen_attacks']) or 'None'}"
    )
    lines.append(
        f"Unseen Attack Records in Test: {comp['unseen_test_label_record_count']:,} "
        f"({comp['unseen_test_label_record_percentage']:.2f}% of KDDTest+)"
    )
    lines.append("")
    lines.append(
        f"  {'Label':<20} {'Train Count':>12} {'Train %':>10} {'Test Count':>12} {'Test %':>10}  {'Presence'}"
    )
    lines.append(f"  {'-' * 74}")
    sorted_labels = sorted(
        comp["label_comparison"].items(),
        key=lambda item: (item[1]["train_count"] + item[1]["test_count"]),
        reverse=True,
    )
    for lbl, info in sorted_labels:
        lines.append(
            f"  {lbl:<20} {info['train_count']:>12,} {info['train_percentage']:>9.3f}% "
            f"{info['test_count']:>12,} {info['test_percentage']:>9.3f}%  {info['present_in']}"
        )
    lines.append("")

    # 5. Categorical Feature Distributions & Unique Values
    lines.append("5. CATEGORICAL FEATURE DISTRIBUTIONS & UNIQUE VALUES")
    lines.append(sub_sep)
    for col in CATEGORICAL_FEATURES:
        tr_cat = train["categorical_features"][col]
        te_cat = test["categorical_features"][col]
        overlap = comp["categorical_category_overlap"][col]
        lines.append(
            f"Feature '{col}': Train unique={tr_cat['unique_count']}, "
            f"Test unique={te_cat['unique_count']}, "
            f"Train-only={overlap['train_only_categories']}, "
            f"Test-only={overlap['test_only_categories']}"
        )
        lines.append(f"  Train unique values: {', '.join(tr_cat['unique_values'])}")
        lines.append(f"  Test  unique values: {', '.join(te_cat['unique_values'])}")
        top_tr = list(tr_cat["distribution"].items())[:10]
        top_te = list(te_cat["distribution"].items())[:10]
        lines.append(
            "  Train Top Categories: "
            + ", ".join(f"{k}={v['count']:,} ({v['percentage']:.2f}%)" for k, v in top_tr)
        )
        lines.append(
            "  Test  Top Categories: "
            + ", ".join(f"{k}={v['count']:,} ({v['percentage']:.2f}%)" for k, v in top_te)
        )
        lines.append("")

    # 6. Numerical Feature Statistics
    lines.append("6. NUMERICAL FEATURE STATISTICS (38 INPUT FEATURES)")
    lines.append(sub_sep)
    for ds_label, stats in [("KDDTrain+", train), ("KDDTest+", test)]:
        lines.append(f"{ds_label} Numerical Summary:")
        lines.append(
            f"  {'Feature':<28} {'Mean':>12} {'Std':>12} {'Min':>10} {'Median':>10} {'Max':>14} {'Zeros %':>9}"
        )
        lines.append(f"  {'-' * 99}")
        for col in NUMERICAL_FEATURES:
            s = stats["numerical_features"][col]
            lines.append(
                f"  {col:<28} {s['mean']:>12.3f} {s['std']:>12.3f} {s['min']:>10.2f} "
                f"{s['median']:>10.2f} {s['max']:>14.2f} {s['zero_percentage']:>8.2f}%"
            )
        lines.append("")

    # 7. Generated Artifacts
    lines.append("7. GENERATED EDA ARTIFACTS")
    lines.append(sub_sep)
    lines.append(f"Report:  {REL_REPORT_PATH.as_posix()}")
    lines.append(f"Summary: {REL_SUMMARY_PATH.as_posix()}")
    lines.append("Plots:")
    for p in summary["generated_plots"]:
        lines.append(f"  - {p}")
    lines.append("")
    return "\n".join(lines)


def run_eda(project_root: Path | None = None) -> dict[str, Any]:
    """Execute the full NSL-KDD EDA pipeline and persist all outputs."""
    config = EDAConfig.from_project_root(project_root)

    train_df = load_nsl_kdd_dataset(config.train_path, "KDDTrain+")
    test_df = load_nsl_kdd_dataset(config.test_path, "KDDTest+")

    train_stats = analyze_single_dataset(train_df, "KDDTrain+")
    test_stats = analyze_single_dataset(test_df, "KDDTest+")
    comparison = compare_train_test(train_df, test_df, train_stats, test_stats)

    generated_plots = generate_all_plots(
        train_df=train_df,
        test_df=test_df,
        train_stats=train_stats,
        test_stats=test_stats,
        plots_dir=config.plots_dir,
    )

    summary: dict[str, Any] = {
        "project": "SentinelAI",
        "dataset": "NSL-KDD",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "train": REL_TRAIN_PATH.as_posix(),
            "test": REL_TEST_PATH.as_posix(),
        },
        "datasets": {
            "train": train_stats,
            "test": test_stats,
        },
        "train_vs_test_comparison": comparison,
        "generated_plots": generated_plots,
    }

    config.eda_dir.mkdir(parents=True, exist_ok=True)
    with config.summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved JSON summary: %s", REL_SUMMARY_PATH.as_posix())

    report_text = format_eda_report(summary)
    with config.report_path.open("w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info("Saved EDA report: %s", REL_REPORT_PATH.as_posix())

    return summary


def main() -> int:
    """CLI entry point for running NSL-KDD Exploratory Data Analysis."""
    try:
        run_eda()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("EDA failed: %s", exc)
        return 1
    logger.info("EDA completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
