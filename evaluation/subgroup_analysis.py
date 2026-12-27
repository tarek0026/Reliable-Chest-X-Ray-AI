"""Build subgroups for one model, split and seed using image-level predictions."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

QUALITY = ("brightness_mean", "contrast_std", "laplacian_variance")


def quality_cutoffs(train_quality):
    """Fit each pair of cutoffs once using the training images only."""
    if "split" in train_quality and not train_quality["split"].eq("train").all():
        raise ValueError("Expected only training rows for quality cutoffs")
    return {key: train_quality[key].quantile([1 / 3, 2 / 3]).tolist() for key in QUALITY}


def prepare_groups(predictions, metadata, cutoffs=None):
    """Use one complete split. Join per-image quality columns to metadata first."""
    if len(predictions) != len(metadata) or set(predictions.image_name) != set(metadata.image_name):
        raise ValueError("Prediction filenames do not match the split")
    required = ["image_name", "label", "prob_uncalibrated", "optimal_threshold"]
    df = metadata.merge(predictions[required], on="image_name", validate="one_to_one",
                        suffixes=("", "_pred"))
    if not df.label.eq(df.label_pred).all() or not df.label.isin([0, 1]).all():
        raise ValueError("Prediction labels disagree with split metadata")
    if (not df.prob_uncalibrated.between(0, 1).all()
            or not df.optimal_threshold.between(0, 1).all()
            or df.optimal_threshold.nunique() != 1):
        raise ValueError("Expected probabilities and one frozen threshold in [0, 1]")
    df["prediction"] = (df.prob_uncalibrated >= df.optimal_threshold).astype(int)
    df["age_group"] = pd.cut(
        df.patient_age, [0, 17, 39, 59, 120], labels=["1-17", "18-39", "40-59", "60+"]
    ).astype("string").fillna("Unknown")
    for name, (low, high) in (cutoffs or {}).items():
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError(f"Invalid quality cutoffs for {name}")
        df[name + "_group"] = pd.cut(
            df[name], [-np.inf, low, high, np.inf], labels=["Low", "Medium", "High"]
        ).astype("string").fillna("Unknown")
    return df


def summarize(df):
    """Report sample sizes and descriptive metrics at the shared threshold."""
    rows = []
    columns = ["view_position", "age_group", "patient_sex"]
    columns += [name + "_group" for name in QUALITY if name + "_group" in df]
    for column in columns:
        for group, subset in df.groupby(column, observed=True, dropna=False):
            tn, fp, fn, tp = confusion_matrix(subset.label, subset.prediction, labels=[0, 1]).ravel()
            rows.append(dict(
                variable=column, group=group, images=len(subset), patients=subset.patient_id.nunique(),
                positives=tp + fn, negatives=tn + fp,
                auroc=roc_auc_score(subset.label, subset.prob_uncalibrated)
                if subset.label.nunique() == 2 else np.nan,
                sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                specificity=tn / (tn + fp) if tn + fp else np.nan,
            ))
    return pd.DataFrame(rows)
