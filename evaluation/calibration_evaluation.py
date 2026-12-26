"""
Shared Probability Calibration & Temperature Scaling Evaluation Suite
=====================================================================
Milestone 2 — Shared Evaluation Task (Ahmed)
Applies to all five models:
  1. Logistic Regression (Pretrained Embeddings)
  2. SVM (Pretrained Embeddings)
  3. ResNet (Transfer Learning)
  4. DenseNet (Transfer Learning)
  5. Small Vision Transformer (ViT)

Protocol Rules Enforced:
  - Temperature Scaling parameter T* is fitted STRICTLY on the Validation Set
    by minimizing Binary Cross-Entropy (Negative Log-Likelihood).
  - The Test Set is NEVER used to fit T* or adjust thresholds.
  - Metrics reported before and after Temperature Scaling:
      * Brier Score
      * Expected Calibration Error (ECE, 15-bin and 10-bin equal-width)
      * Adaptive / Quantile ECE (15 equal-mass bins)
      * Maximum Calibration Error (MCE)
      * Negative Log-Likelihood (NLL / Log-Loss)
      * AUROC & AUPRC (verified invariant under monotonic temperature scaling)
  - Visual outputs:
      * Per-model Reliability Diagrams (Before vs. After Temperature Scaling)
      * Combined multi-model Reliability Diagram grid
      * Before vs. After Brier Score & ECE comparison charts

Agreed Unified Prediction CSV Schema:
  Required columns:
    - image_name : str (unique image identifier, e.g., '00000014_000.png')
    - label      : int (ground truth binary label: 0 = Normal, 1 = Abnormal)
    - prob_uncalibrated : float in [0, 1] (predicted P(Abnormal) before TS)
  Optional (recommended) columns:
    - raw_logit  : float (pre-sigmoid logit or SVM margin; if omitted,
                          recovered via logit(clip(prob_uncalibrated)))
    - patient_id, binary_label, split, model_name, etc.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


EPS = 1e-7


def probs_to_logits(probs: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Convert probabilities in [0, 1] safely to log-odds (logits)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return logit(p)


def extract_logits(df: pd.DataFrame) -> np.ndarray:
    """Extract raw logits if present; otherwise recover from uncalibrated probs."""
    if "raw_logit" in df.columns and not df["raw_logit"].isna().any():
        return df["raw_logit"].to_numpy(dtype=np.float64)
    prob_col = _resolve_prob_column(df)
    return probs_to_logits(df[prob_col].to_numpy(dtype=np.float64))


def _resolve_prob_column(df: pd.DataFrame) -> str:
    for col in ("prob_uncalibrated", "abnormal_probability", "y_prob", "prob", "probability"):
        if col in df.columns:
            return col
    raise KeyError(
        f"No probability column found. Expected one of "
        f"['prob_uncalibrated', 'abnormal_probability', 'y_prob', 'prob', 'probability'], "
        f"got {list(df.columns)}"
    )


def _resolve_label_column(df: pd.DataFrame) -> str:
    for col in ("label", "y_true", "target"):
        if col in df.columns:
            return col
    raise KeyError(
        f"No label column found. Expected one of ['label', 'y_true', 'target'], "
        f"got {list(df.columns)}"
    )


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    bounds: Tuple[float, float] = (0.05, 20.0),
) -> float:
    """
    Fit scalar temperature T* > 0 on the VALIDATION set by minimizing NLL:
        p_cal = sigmoid(val_logits / T)
    """
    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.float64)

    def nll(temperature: float) -> float:
        p = np.clip(expit(z / temperature), EPS, 1.0 - EPS)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    result = minimize_scalar(nll, bounds=bounds, method="bounded")
    if not result.success:
        raise RuntimeError(f"Temperature scaling optimization failed: {result.message}")
    return float(result.x)


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply a frozen scalar temperature T* to logits and return calibrated probabilities."""
    z = np.asarray(logits, dtype=np.float64)
    return expit(z / float(temperature))


def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> pd.DataFrame:
    """
    Compute per-bin calibration statistics for binary positive-class probabilities.

    Parameters
    ----------
    y_true : array-like of {0, 1}
    y_prob : array-like of floats in [0, 1]
    n_bins : int, default 15
    strategy : {'uniform', 'quantile'}
        'uniform' uses equal-width bins over [0, 1] (standard ECE).
        'quantile' uses equal-mass bins (Adaptive ECE).
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)

    if strategy == "uniform":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.quantile(p, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
    else:
        raise ValueError(f"Unknown binning strategy: {strategy}")

    rows = []
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count > 0:
            mean_pred = float(p[mask].mean())
            frac_pos = float(y[mask].mean())
            gap = abs(frac_pos - mean_pred)
        else:
            mean_pred = np.nan
            frac_pos = np.nan
            gap = 0.0
        rows.append(
            {
                "bin_idx": idx,
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "bin_center": float(0.5 * (lo + hi)),
                "count": count,
                "weight": count / n if n > 0 else 0.0,
                "mean_predicted_prob": mean_pred,
                "empirical_positive_rate": frac_pos,
                "abs_gap": gap,
            }
        )
    return pd.DataFrame(rows)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Expected Calibration Error (ECE)."""
    bins_df = compute_calibration_bins(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    return float((bins_df["weight"] * bins_df["abs_gap"]).sum())


def compute_mce(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Maximum Calibration Error (MCE) across non-empty equal-width bins."""
    bins_df = compute_calibration_bins(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    non_empty = bins_df[bins_df["count"] > 0]
    return float(non_empty["abs_gap"].max()) if len(non_empty) > 0 else 0.0


def evaluate_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, float]:
    """Compute comprehensive calibration and discrimination metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), EPS, 1.0 - EPS)
    return {
        "brier_score": float(brier_score_loss(y, p)),
        "ece_15": compute_ece(y, p, n_bins=15, strategy="uniform"),
        "ece_10": compute_ece(y, p, n_bins=10, strategy="uniform"),
        "adaptive_ece_15": compute_ece(y, p, n_bins=15, strategy="quantile"),
        "mce_15": compute_mce(y, p, n_bins=15),
        "nll": float(log_loss(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
    }


def plot_reliability_diagram_pair(
    y_true: np.ndarray,
    prob_before: np.ndarray,
    prob_after: np.ndarray,
    model_name: str,
    split_name: str,
    temperature: float,
    n_bins: int = 15,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot side-by-side Reliability Diagrams (Before vs. After Temperature Scaling)
    with calibration gap shading and predicted-probability histograms.
    """
    metrics_before = evaluate_calibration_metrics(y_true, prob_before, n_bins=n_bins)
    metrics_after = evaluate_calibration_metrics(y_true, prob_after, n_bins=n_bins)

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 8.5), gridspec_kw={"height_ratios": [3.2, 1.1]}, sharex=True
    )

    panels = [
        (
            0,
            prob_before,
            metrics_before,
            f"Before Temperature Scaling (T = 1.000)",
            "#d95f02",
        ),
        (
            1,
            prob_after,
            metrics_after,
            f"After Temperature Scaling (T* = {temperature:.4f})",
            "#1b9e77",
        ),
    ]

    bin_width = 1.0 / n_bins
    for col_idx, probs, m, subtitle, color in panels:
        ax_rel = axes[0, col_idx]
        ax_hist = axes[1, col_idx]

        bins_df = compute_calibration_bins(y_true, probs, n_bins=n_bins, strategy="uniform")
        non_empty = bins_df[bins_df["count"] > 0]

        # Perfect calibration diagonal
        ax_rel.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="Perfect calibration")

        # Empirical accuracy bars
        ax_rel.bar(
            non_empty["bin_center"],
            non_empty["empirical_positive_rate"],
            width=bin_width * 0.88,
            alpha=0.55,
            color=color,
            edgecolor="black",
            linewidth=0.7,
            label="Empirical Abnormal Rate",
        )

        # Calibration gap bars (red hatched region between empirical and predicted)
        for _, row in non_empty.iterrows():
            emp = row["empirical_positive_rate"]
            pred = row["mean_predicted_prob"]
            bottom = min(emp, pred)
            height = abs(emp - pred)
            ax_rel.bar(
                row["bin_center"],
                height,
                bottom=bottom,
                width=bin_width * 0.88,
                color="#e41a1c",
                alpha=0.25,
                edgecolor="#e41a1c",
                hatch="//",
                linewidth=0.6,
            )

        # Reliability curve overlay
        ax_rel.plot(
            non_empty["mean_predicted_prob"],
            non_empty["empirical_positive_rate"],
            marker="o",
            markersize=5,
            linewidth=2.0,
            color="#222222",
            label="Calibration Curve",
        )

        # Metrics callout box
        stats_text = (
            f"Brier Score : {m['brier_score']:.4f}\n"
            f"ECE ({n_bins} bins): {m['ece_15']:.4f}\n"
            f"ECE (10 bins): {m['ece_10']:.4f}\n"
            f"NLL         : {m['nll']:.4f}\n"
            f"AUROC       : {m['auroc']:.4f}"
        )
        ax_rel.text(
            0.03,
            0.97,
            stats_text,
            transform=ax_rel.transAxes,
            fontsize=9.5,
            family="monospace",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

        ax_rel.set_title(subtitle, fontsize=11.5, fontweight="bold")
        ax_rel.set_ylabel("Empirical Fraction of Positives (Abnormal)", fontsize=10.5)
        ax_rel.set_xlim(0.0, 1.0)
        ax_rel.set_ylim(0.0, 1.0)
        ax_rel.grid(True, linestyle=":", alpha=0.5)
        ax_rel.legend(loc="lower right", fontsize=9)

        # Histogram of predicted probabilities
        ax_hist.hist(
            probs,
            bins=np.linspace(0.0, 1.0, n_bins + 1),
            color=color,
            alpha=0.75,
            edgecolor="black",
            linewidth=0.6,
        )
        ax_hist.set_xlabel("Mean Predicted Probability P(Abnormal)", fontsize=10.5)
        ax_hist.set_ylabel("Count", fontsize=10)
        ax_hist.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Reliability Diagram — {model_name} ({split_name} Set, N = {len(y_true):,})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig


def evaluate_model_predictions(
    model_name: str,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    n_bins: int = 15,
    figures_dir: Optional[Path] = None,
) -> Tuple[List[Dict], Dict[str, pd.DataFrame]]:
    """
    Run the full shared calibration protocol for a single model:
      1. Fit Temperature Scaling T* strictly on Validation Set.
      2. Compute Before vs. After metrics on Validation Set.
      3. If Test Set predictions are provided, apply frozen T* and compute
         Before vs. After metrics on Test Set.
      4. Optionally generate and save Reliability Diagrams.
    """
    lbl_col_val = _resolve_label_column(val_df)
    prob_col_val = _resolve_prob_column(val_df)
    y_val = val_df[lbl_col_val].to_numpy(dtype=int)
    p_val_before = val_df[prob_col_val].to_numpy(dtype=np.float64)
    z_val = extract_logits(val_df)

    temperature = fit_temperature_scaling(z_val, y_val)
    p_val_after = apply_temperature_scaling(z_val, temperature)

    records: List[Dict] = []
    calibrated_dfs: Dict[str, pd.DataFrame] = {}

    # Validation summary
    m_val_before = evaluate_calibration_metrics(y_val, p_val_before, n_bins=n_bins)
    m_val_after = evaluate_calibration_metrics(y_val, p_val_after, n_bins=n_bins)
    records.append(_format_row(model_name, "validation", "before_ts", 1.0, m_val_before))
    records.append(_format_row(model_name, "validation", "after_ts", temperature, m_val_after))

    val_out = val_df.copy()
    val_out["prob_calibrated"] = p_val_after
    val_out["temperature"] = temperature
    calibrated_dfs["validation"] = val_out

    safe_slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    if figures_dir is not None:
        fig_val = plot_reliability_diagram_pair(
            y_val,
            p_val_before,
            p_val_after,
            model_name=model_name,
            split_name="Validation",
            temperature=temperature,
            n_bins=n_bins,
            save_path=Path(figures_dir) / f"reliability_{safe_slug}_validation.png",
        )
        plt.close(fig_val)

    # Frozen Test evaluation
    if test_df is not None:
        lbl_col_test = _resolve_label_column(test_df)
        prob_col_test = _resolve_prob_column(test_df)
        y_test = test_df[lbl_col_test].to_numpy(dtype=int)
        p_test_before = test_df[prob_col_test].to_numpy(dtype=np.float64)
        z_test = extract_logits(test_df)
        p_test_after = apply_temperature_scaling(z_test, temperature)

        m_test_before = evaluate_calibration_metrics(y_test, p_test_before, n_bins=n_bins)
        m_test_after = evaluate_calibration_metrics(y_test, p_test_after, n_bins=n_bins)
        records.append(_format_row(model_name, "test", "before_ts", 1.0, m_test_before))
        records.append(_format_row(model_name, "test", "after_ts", temperature, m_test_after))

        test_out = test_df.copy()
        test_out["prob_calibrated"] = p_test_after
        test_out["temperature"] = temperature
        calibrated_dfs["test"] = test_out

        if figures_dir is not None:
            fig_test = plot_reliability_diagram_pair(
                y_test,
                p_test_before,
                p_test_after,
                model_name=model_name,
                split_name="Test",
                temperature=temperature,
                n_bins=n_bins,
                save_path=Path(figures_dir) / f"reliability_{safe_slug}_test.png",
            )
            plt.close(fig_test)

    return records, calibrated_dfs


def _format_row(
    model_name: str, split: str, stage: str, temperature: float, metrics: Dict[str, float]
) -> Dict:
    return {
        "model": model_name,
        "split": split,
        "stage": stage,
        "temperature": round(float(temperature), 6),
        "brier_score": round(metrics["brier_score"], 6),
        "ece_15": round(metrics["ece_15"], 6),
        "ece_10": round(metrics["ece_10"], 6),
        "adaptive_ece_15": round(metrics["adaptive_ece_15"], 6),
        "mce_15": round(metrics["mce_15"], 6),
        "nll": round(metrics["nll"], 6),
        "auroc": round(metrics["auroc"], 6),
        "auprc": round(metrics["auprc"], 6),
    }


def plot_multi_model_calibration_comparison(
    summary_df: pd.DataFrame,
    split: str = "test",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot grouped bar comparison of Brier Score, ECE (15-bin), and NLL before vs. after TS."""
    sub = summary_df[summary_df["split"] == split]
    models = list(sub["model"].unique())
    metrics_spec = [
        ("brier_score", "Brier Score (Lower is Better)"),
        ("ece_15", "ECE — 15 Bins (Lower is Better)"),
        ("nll", "Negative Log-Likelihood (Lower is Better)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(models))
    width = 0.34

    for ax, (col, title) in zip(axes, metrics_spec):
        before_vals = [
            float(sub[(sub["model"] == m) & (sub["stage"] == "before_ts")][col].iloc[0])
            for m in models
        ]
        after_vals = [
            float(sub[(sub["model"] == m) & (sub["stage"] == "after_ts")][col].iloc[0])
            for m in models
        ]
        b1 = ax.bar(x - width / 2, before_vals, width, label="Before TS", color="#d95f02", edgecolor="black", alpha=0.85)
        b2 = ax.bar(x + width / 2, after_vals, width, label="After TS", color="#1b9e77", edgecolor="black", alpha=0.85)

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(fontsize=9)
        ax.set_ylim(0, max(before_vals + after_vals) * 1.22)

    fig.suptitle(
        f"Calibration Comparison Before vs. After Temperature Scaling ({split.capitalize()} Set)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def discover_and_evaluate_all_models(
    predictions_dir: Path,
    output_dir: Path,
    n_bins: int = 15,
) -> pd.DataFrame:
    """
    Auto-discover all `<model_slug>_validation_predictions.csv` (and matching
    `<model_slug>_test_predictions.csv`) inside `predictions_dir` and run the
    complete Shared Calibration Evaluation pipeline across all discovered models.
    """
    predictions_dir = Path(predictions_dir)
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    pretty_names = {
        "logistic_regression": "Logistic Regression",
        "svm": "SVM (Embeddings Only)",
        "svm_embeddings_only": "SVM (Embeddings Only)",
        "svm_embeddings_metadata": "SVM (Embeddings + Metadata)",
        "resnet": "ResNet",
        "densenet": "DenseNet",
        "vit": "Small ViT",
    }

    val_files = sorted(predictions_dir.glob("*_validation_predictions.csv"))
    if not val_files:
        raise FileNotFoundError(
            f"No '*_validation_predictions.csv' files found in {predictions_dir}"
        )

    all_records: List[Dict] = []
    temperatures: Dict[str, float] = {}

    for val_path in val_files:
        slug = val_path.name.replace("_validation_predictions.csv", "")
        model_name = pretty_names.get(slug, slug.replace("_", " ").title())
        test_path = predictions_dir / f"{slug}_test_predictions.csv"

        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path) if test_path.exists() else None

        recs, _ = evaluate_model_predictions(
            model_name=model_name,
            val_df=val_df,
            test_df=test_df,
            n_bins=n_bins,
            figures_dir=figures_dir,
        )
        all_records.extend(recs)
        for r in recs:
            if r["split"] == "validation" and r["stage"] == "after_ts":
                temperatures[model_name] = r["temperature"]

    summary_df = pd.DataFrame(all_records)
    summary_csv = output_dir / "calibration_comparison_all_models.csv"
    summary_df.to_csv(summary_csv, index=False)

    with (output_dir / "fitted_temperatures.json").open("w", encoding="utf-8") as f:
        json.dump(temperatures, f, indent=2)

    for split in summary_df["split"].unique():
        fig = plot_multi_model_calibration_comparison(
            summary_df,
            split=split,
            save_path=figures_dir / f"brier_ece_before_after_{split}.png",
        )
        plt.close(fig)

    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run shared calibration & temperature scaling evaluation across all models."
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("outputs/predictions"),
        help="Directory containing <model>_validation_predictions.csv and <model>_test_predictions.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/calibration"),
        help="Directory to save calibration tables, fitted temperatures, and Reliability Diagrams",
    )
    parser.add_argument("--n-bins", type=int, default=15, help="Number of bins for ECE & Reliability Diagrams")
    args = parser.parse_args()

    summary_df = discover_and_evaluate_all_models(
        predictions_dir=args.predictions_dir,
        output_dir=args.output_dir,
        n_bins=args.n_bins,
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
