"""Exploratory data analysis for the processed AI4I 2020 dataset.

The module reads ``data/processed/machine_data_clean.csv`` (produced by
``scripts.etl``), reports class imbalance, and writes twelve high-resolution
PNG visualizations to ``visualizations/eda/``.

Run independently with::

    python -m scripts.eda

No plots are displayed interactively; the non-interactive Agg backend is used.
The visualizations describe associations in the data and do not establish
causal relationships.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from scripts.etl import (
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    MEASUREMENT_COLUMNS,
    OUTPUT_COLUMNS,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TYPE_COLUMN,
    ClassBalance,
    calculate_class_balance,
    configure_logging,
    resolve_project_path,
)

EDA_OUTPUT_DIR = PROJECT_ROOT / "visualizations" / "eda"
SAVE_DPI = 200

TARGET_DISPLAY_COLUMN = "Failure status"
FAILURE_LABELS = {0: "No failure", 1: "Failure"}
FAILURE_ORDER = [FAILURE_LABELS[0], FAILURE_LABELS[1]]
FAILURE_PALETTE = {
    FAILURE_LABELS[0]: "#4C72B0",
    FAILURE_LABELS[1]: "#C44E52",
}
MACHINE_TYPE_ORDER = ["L", "M", "H"]
NUMERIC_FEATURE_COLUMNS = [
    column for column in FEATURE_COLUMNS if column != TYPE_COLUMN
]

LOGGER = logging.getLogger(__name__)


def load_processed_data(
    csv_path: Path | str = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Load and lightly validate the ETL-processed dataset for EDA.

    Raises:
        FileNotFoundError: If the processed CSV does not exist.
        PermissionError: If it is not readable.
        RuntimeError: If the CSV is empty or malformed.
        ValueError: If required columns, values, or completeness are invalid.
    """
    source = resolve_project_path(csv_path)
    LOGGER.info("Loading processed dataset from %s", source)

    if not source.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {source}. Run "
            "'python -m scripts.etl' first."
        )
    if not os.access(source, os.R_OK):
        raise PermissionError(f"Processed dataset is not readable: {source}")

    try:
        data = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise RuntimeError(f"Processed dataset is empty: {source}") from exc
    except pd.errors.ParserError as exc:
        raise RuntimeError(
            f"Processed dataset is malformed: {source}: {exc}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise RuntimeError(
            f"Processed dataset is not valid UTF-8 text: {source}: {exc}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"Could not read the processed dataset at {source}: {exc}"
        ) from exc

    if data.empty:
        raise RuntimeError(
            f"Processed dataset at {source} contains no data rows."
        )

    missing_columns = [
        column for column in OUTPUT_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Processed dataset is missing expected columns: "
            + ", ".join(missing_columns)
        )

    extra_columns = [
        column for column in data.columns if column not in OUTPUT_COLUMNS
    ]
    if extra_columns:
        leakage = [
            column for column in extra_columns if column in EXCLUDED_COLUMNS
        ]
        if leakage:
            LOGGER.warning(
                "Leakage columns are present in the processed dataset and "
                "will be ignored: %s",
                ", ".join(leakage),
            )
        LOGGER.warning(
            "Ignoring unexpected processed columns: %s",
            ", ".join(extra_columns),
        )

    selected = data.loc[:, OUTPUT_COLUMNS].copy()

    missing_cells = int(selected.isna().sum().sum())
    if missing_cells:
        counts = selected.isna().sum()
        details = ", ".join(
            f"{column}={int(count)}"
            for column, count in counts.items()
            if count
        )
        raise ValueError(
            f"Processed dataset contains {missing_cells} missing cell(s) "
            f"({details}). Re-run the ETL pipeline before EDA."
        )

    invalid_target = ~selected[TARGET_COLUMN].isin([0, 1])
    if invalid_target.any():
        raise ValueError(
            f"Processed target '{TARGET_COLUMN}' must contain only 0 and 1."
        )

    invalid_types = ~selected[TYPE_COLUMN].isin(MACHINE_TYPE_ORDER)
    if invalid_types.any():
        raise ValueError(
            "Processed 'Type' column must contain only L, M, and H."
        )

    non_numeric = [
        column
        for column in OUTPUT_COLUMNS
        if column != TYPE_COLUMN
        and not pd.api.types.is_numeric_dtype(selected[column])
    ]
    if non_numeric:
        raise TypeError(
            "Processed numeric columns have non-numeric dtypes: "
            + ", ".join(non_numeric)
        )

    LOGGER.info(
        "Processed dataset dimensions: %d rows x %d columns",
        selected.shape[0],
        selected.shape[1],
    )
    LOGGER.info("Processed dataset data types:\n%s", selected.dtypes.to_string())

    balance = calculate_class_balance(selected[TARGET_COLUMN])
    log_class_imbalance(balance)
    if len(balance.counts) < 2:
        LOGGER.warning(
            "Processed dataset contains a single target class; class-related "
            "plots will be trivial."
        )

    return selected


def log_class_imbalance(balance: ClassBalance) -> None:
    """Log class counts, percentages, and the minority-to-majority ratio."""
    LOGGER.info("Class imbalance analysis:")
    for label, count in balance.counts.items():
        name = FAILURE_LABELS.get(label, f"Class {label}")
        LOGGER.info(
            "  %s (%d): %d record(s) (%.2f%%)",
            name,
            label,
            count,
            balance.percentages[label],
        )

    if (
        balance.minority_to_majority_ratio is not None
        and balance.majority_to_minority_ratio is not None
    ):
        LOGGER.info(
            "  Minority-to-majority ratio: %.4f (1 minority record per "
            "%.2f majority records)",
            balance.minority_to_majority_ratio,
            balance.majority_to_minority_ratio,
        )
        LOGGER.info(
            "  Minority class: %s; majority class: %s",
            balance.minority_class,
            balance.majority_class,
        )
    else:
        LOGGER.info("  Minority-to-majority ratio: n/a (single-class target)")
    LOGGER.info(
        "  No SMOTE, undersampling, oversampling, or other balancing applied."
    )


def _configure_plot_style() -> None:
    """Apply a consistent, readable visual style for all EDA figures."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": SAVE_DPI,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.facecolor": "white",
        }
    )


def _with_failure_labels(data: pd.DataFrame) -> pd.DataFrame:
    """Return a plotting copy with a readable failure-status column."""
    plot_data = data.copy()
    plot_data[TARGET_DISPLAY_COLUMN] = plot_data[TARGET_COLUMN].map(
        FAILURE_LABELS
    )
    return plot_data


def _save_figure(fig: plt.Figure, destination: Path) -> Path:
    """Save a figure at high resolution and always close it."""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            destination,
            dpi=SAVE_DPI,
            bbox_inches="tight",
            facecolor="white",
        )
    except OSError as exc:
        raise OSError(
            f"Could not save visualization to {destination}: {exc}"
        ) from exc
    finally:
        plt.close(fig)

    LOGGER.info("Saved visualization: %s", destination)
    return destination


def _annotate_counts(ax: plt.Axes, counts: pd.Series, total: int) -> None:
    """Add count and percentage labels above the bars of a countplot."""
    counts = counts.reset_index(drop=True)
    for patch in ax.patches:
        position = int(round(patch.get_x() + patch.get_width() / 2))
        if not 0 <= position < len(counts):
            continue
        count = int(counts.iloc[position])
        label = f"{count:,}\n({(count / total) * 100:.2f}%)"
        ax.annotate(
            label,
            (patch.get_x() + patch.get_width() / 2, patch.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def plot_failure_class_distribution(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot the machine-failure class distribution."""
    plot_data = _with_failure_labels(data)
    counts = (
        plot_data[TARGET_DISPLAY_COLUMN]
        .value_counts()
        .reindex(FAILURE_ORDER)
        .fillna(0)
        .astype(int)
    )
    total = int(counts.sum())

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.countplot(
        data=plot_data,
        x=TARGET_DISPLAY_COLUMN,
        hue=TARGET_DISPLAY_COLUMN,
        order=FAILURE_ORDER,
        hue_order=FAILURE_ORDER,
        palette=FAILURE_PALETTE,
        legend=False,
        ax=ax,
    )
    _annotate_counts(ax, counts, total)
    ax.set_title("Machine Failure Class Distribution")
    ax.set_xlabel("Machine failure status")
    ax.set_ylabel("Number of records")
    ax.set_ylim(0, counts.max() * 1.18 if counts.max() else 1)
    caption = "No balancing was applied."
    if counts[FAILURE_LABELS[1]] < counts[FAILURE_LABELS[0]]:
        caption = (
            "The failure class is the minority class; no balancing was applied."
        )
    fig.text(
        0.5,
        -0.02,
        caption,
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(
        fig, output_dir / "01_failure_class_distribution.png"
    )


def plot_machine_type_distribution(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot the distribution of machine types L, M, and H."""
    counts = (
        data[TYPE_COLUMN]
        .value_counts()
        .reindex(MACHINE_TYPE_ORDER)
        .fillna(0)
        .astype(int)
    )
    total = int(counts.sum())

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.countplot(
        data=data,
        x=TYPE_COLUMN,
        hue=TYPE_COLUMN,
        order=MACHINE_TYPE_ORDER,
        hue_order=MACHINE_TYPE_ORDER,
        legend=False,
        palette="viridis",
        ax=ax,
    )
    _annotate_counts(ax, counts, total)
    ax.set_title("Machine Type Distribution")
    ax.set_xlabel("Machine type")
    ax.set_ylabel("Number of records")
    ax.set_ylim(0, counts.max() * 1.18 if counts.max() else 1)
    return _save_figure(
        fig, output_dir / "02_machine_type_distribution.png"
    )


def _plot_histogram(
    data: pd.DataFrame,
    column: str,
    output_dir: Path,
    filename: str,
    title: str,
) -> Path:
    """Plot a numeric distribution with mean and median reference lines."""
    values = data[column]
    mean_value = values.mean()
    median_value = values.median()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.histplot(
        data=data,
        x=column,
        bins=30,
        kde=True,
        color="#2A6F97",
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )
    ax.axvline(
        mean_value,
        color="#D62828",
        linestyle="--",
        linewidth=1.8,
        label=f"Mean: {mean_value:.2f}",
    )
    ax.axvline(
        median_value,
        color="#2A9D8F",
        linestyle=":",
        linewidth=2.0,
        label=f"Median: {median_value:.2f}",
    )
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Number of records")
    ax.legend(frameon=True)
    return _save_figure(fig, output_dir / filename)


def plot_air_temperature_distribution(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot the air-temperature distribution."""
    return _plot_histogram(
        data,
        "Air temperature [K]",
        output_dir,
        "03_air_temperature_distribution.png",
        "Air Temperature Distribution",
    )


def plot_process_temperature_distribution(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot the process-temperature distribution."""
    return _plot_histogram(
        data,
        "Process temperature [K]",
        output_dir,
        "04_process_temperature_distribution.png",
        "Process Temperature Distribution",
    )


def plot_rotational_speed_distribution(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot the rotational-speed distribution."""
    return _plot_histogram(
        data,
        "Rotational speed [rpm]",
        output_dir,
        "05_rotational_speed_distribution.png",
        "Rotational Speed Distribution",
    )


def plot_torque_distribution(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot the torque distribution."""
    return _plot_histogram(
        data,
        "Torque [Nm]",
        output_dir,
        "06_torque_distribution.png",
        "Torque Distribution",
    )


def plot_tool_wear_distribution(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot the tool-wear distribution."""
    return _plot_histogram(
        data,
        "Tool wear [min]",
        output_dir,
        "07_tool_wear_distribution.png",
        "Tool Wear Distribution",
    )


def _plot_scatter(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    output_dir: Path,
    filename: str,
    title: str,
) -> Path:
    """Plot two measurements colored by failure status."""
    plot_data = _with_failure_labels(data)
    correlation = data[[x_column, y_column]].corr().iloc[0, 1]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    sns.scatterplot(
        data=plot_data,
        x=x_column,
        y=y_column,
        hue=TARGET_DISPLAY_COLUMN,
        hue_order=FAILURE_ORDER,
        palette=FAILURE_PALETTE,
        alpha=0.6,
        s=22,
        edgecolor=None,
        ax=ax,
    )
    ax.set_title(f"{title}\nPearson correlation: r = {correlation:.3f}")
    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)
    ax.legend(title="Machine failure", loc="best", frameon=True)
    return _save_figure(fig, output_dir / filename)


def plot_air_vs_process_temperature(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot air temperature against process temperature."""
    return _plot_scatter(
        data,
        "Air temperature [K]",
        "Process temperature [K]",
        output_dir,
        "08_air_vs_process_temperature.png",
        "Air Temperature vs Process Temperature",
    )


def plot_torque_vs_rotational_speed(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot torque against rotational speed."""
    return _plot_scatter(
        data,
        "Rotational speed [rpm]",
        "Torque [Nm]",
        output_dir,
        "09_torque_vs_rotational_speed.png",
        "Torque vs Rotational Speed",
    )


def plot_tool_wear_vs_failure(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Compare tool wear between failed and non-failed machines."""
    plot_data = _with_failure_labels(data)
    counts = plot_data[TARGET_DISPLAY_COLUMN].value_counts()
    tick_labels = [
        f"{label}\n(n={int(counts.get(label, 0)):,})"
        for label in FAILURE_ORDER
    ]

    fig, ax = plt.subplots(figsize=(8.5, 6))
    sns.boxplot(
        data=plot_data,
        x=TARGET_DISPLAY_COLUMN,
        y="Tool wear [min]",
        hue=TARGET_DISPLAY_COLUMN,
        order=FAILURE_ORDER,
        hue_order=FAILURE_ORDER,
        palette=FAILURE_PALETTE,
        width=0.5,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 6,
        },
        legend=False,
        ax=ax,
    )
    ax.set_xticks(range(len(FAILURE_ORDER)))
    ax.set_xticklabels(tick_labels)
    ax.set_title("Tool Wear by Machine Failure Status")
    ax.set_xlabel("Machine failure status")
    ax.set_ylabel("Tool wear [min]")
    fig.text(
        0.5,
        -0.02,
        "Boxes show the interquartile range; diamonds show group means.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(
        fig, output_dir / "10_tool_wear_vs_failure.png"
    )


def plot_correlation_heatmap(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot a Pearson correlation heatmap for numeric features and target."""
    columns = NUMERIC_FEATURE_COLUMNS + [TARGET_COLUMN]
    correlation = data[columns].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8, "label": "Pearson correlation"},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Heatmap: Numeric Features and Machine Failure"
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.text(
        0.5,
        -0.02,
        "Correlation measures association only and does not imply causation.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(
        fig, output_dir / "11_feature_correlation_heatmap.png"
    )


def plot_numeric_distributions_by_failure(
    data: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot each numeric feature grouped by machine failure status."""
    plot_data = _with_failure_labels(data)
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 10),
        constrained_layout=True,
    )
    flat_axes = axes.flatten()

    for ax, column in zip(flat_axes, NUMERIC_FEATURE_COLUMNS):
        sns.boxplot(
            data=plot_data,
            x=TARGET_DISPLAY_COLUMN,
            y=column,
            hue=TARGET_DISPLAY_COLUMN,
            order=FAILURE_ORDER,
            hue_order=FAILURE_ORDER,
            palette=FAILURE_PALETTE,
            width=0.5,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markersize": 5,
            },
            legend=False,
            ax=ax,
        )
        ax.set_title(column, fontsize=12)
        ax.set_xlabel("")
        ax.set_ylabel("")

    for ax in flat_axes[len(NUMERIC_FEATURE_COLUMNS) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Numeric Feature Distributions by Machine Failure Status",
        fontsize=16,
        fontweight="bold",
    )
    return _save_figure(
        fig, output_dir / "12_numeric_distributions_by_failure.png"
    )


def run_eda(
    processed_path: Path | str = PROCESSED_DATA_PATH,
    output_dir: Path | str = EDA_OUTPUT_DIR,
) -> list[Path]:
    """Run the EDA pipeline and return the generated visualization paths."""
    source = resolve_project_path(processed_path)
    destination = resolve_project_path(output_dir)
    LOGGER.info("EDA pipeline started.")

    data = load_processed_data(source)
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(
            f"Could not create visualization directory {destination}: {exc}"
        ) from exc

    _configure_plot_style()
    generated = [
        plot_failure_class_distribution(data, destination),
        plot_machine_type_distribution(data, destination),
        plot_air_temperature_distribution(data, destination),
        plot_process_temperature_distribution(data, destination),
        plot_rotational_speed_distribution(data, destination),
        plot_torque_distribution(data, destination),
        plot_tool_wear_distribution(data, destination),
        plot_air_vs_process_temperature(data, destination),
        plot_torque_vs_rotational_speed(data, destination),
        plot_tool_wear_vs_failure(data, destination),
        plot_correlation_heatmap(data, destination),
        plot_numeric_distributions_by_failure(data, destination),
    ]

    LOGGER.info(
        "EDA pipeline completed: %d visualizations written to %s",
        len(generated),
        destination,
    )
    return generated


def main() -> int:
    """Run the EDA pipeline and return a process exit code."""
    configure_logging()
    try:
        run_eda()
    except OSError as exc:
        LOGGER.error("EDA pipeline stopped due to a file-system error: %s", exc)
        return 1
    except (ValueError, TypeError, RuntimeError) as exc:
        LOGGER.error("EDA pipeline stopped due to a data error: %s", exc)
        return 1
    except Exception:
        LOGGER.exception("EDA pipeline failed with an unexpected error.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
