"""Patient-cluster bootstrap intervals and separate training-seed summaries."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def patient_auroc_ci(df, repetitions=2000, seed=42):
    """Resample patients with replacement, keeping every image and repeat."""
    if repetitions < 1 or df.empty or df.patient_id.isna().any():
        raise ValueError("Expected patient IDs and at least one bootstrap repetition")
    ids, codes = np.unique(df.patient_id.to_numpy(), return_inverse=True)
    y = df.label.to_numpy()
    p = df.prob_uncalibrated.to_numpy()
    rng = np.random.default_rng(seed)
    scores = []
    if np.unique(y).size == 2:
        for _ in range(repetitions):
            sample = rng.integers(len(ids), size=len(ids))
            weights = np.bincount(sample, minlength=len(ids))[codes]
            if np.unique(y[weights > 0]).size == 2:
                scores.append(roc_auc_score(y, p, sample_weight=weights))
    low, high = np.percentile(scores, [2.5, 97.5]) if scores else (np.nan, np.nan)
    return dict(ci_low=low, ci_high=high, valid_repetitions=len(scores), repetitions=repetitions)


def summarize_seeds(results, metrics=("auroc", "sensitivity", "specificity")):
    """Summarize one row per model and seed for a single split and subgroup."""
    if results.duplicated(["model_name", "seed"]).any():
        raise ValueError("Expected one row per model and seed")
    return results.groupby("model_name")[list(metrics)].agg(["count", "mean", "std"])
