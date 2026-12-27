"""Regression checks for patient sampling, split alignment and subgroup metrics."""
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from evaluation.validation_results import bootstrap
from evaluation.subgroup_analysis import quality_cutoffs, prepare_groups, QUALITY


class ValidationChecks(unittest.TestCase):
    def test_bootstrap_matches_explicit_resampling_with_ties(self):
        ids = np.array([1,1,2,3,4,4,5])
        y = np.array([1,0,1,0,1,0,0])
        scores = np.array([.25,.25,.62,.62,.86,.54,.37])
        flags = (scores >= .5).astype(int)
        actual = bootstrap(y,scores,flags,ids,130)
        rng = np.random.default_rng(42)
        expected = []
        for _ in range(130):
            patients = rng.choice(np.unique(ids),size=5,replace=True)
            idx = np.concatenate([np.where(ids==patient)[0] for patient in patients])
            labels, p, pred = y[idx], scores[idx], flags[idx]
            expected.append([
                roc_auc_score(labels,p) if len(np.unique(labels))==2 else np.nan,
                average_precision_score(labels,p) if labels.sum() else np.nan,
                pred[labels==1].mean() if labels.sum() else np.nan,
                1-pred[labels==0].mean() if (labels==0).sum() else np.nan,
                f1_score(labels,pred,zero_division=np.nan), (labels==pred).mean()
            ])
        np.testing.assert_allclose(actual,expected,atol=1e-12,equal_nan=True)

    def test_only_train_defines_bands(self):
        quality = pd.DataFrame({key: range(10) for key in QUALITY})
        quality["split"] = "train"
        self.assertEqual(quality_cutoffs(quality)[QUALITY[0]], [3.,6.])
        quality.loc[0,"split"] = "validation"
        with self.assertRaises(ValueError):
            quality_cutoffs(quality)

    def test_join_by_name_and_reject_mismatched_ids(self):
        m = pd.DataFrame(dict(image_name=["a","b"],patient_age=[0,60],label=[0,1]))
        p = pd.DataFrame(dict(image_name=["b","a"],label=[1,0],
                              prob_uncalibrated=[.4,.3],optimal_threshold=[.4,.4]))
        grouped = prepare_groups(p,m)
        self.assertEqual(grouped.prediction.tolist(),[0,1])
        self.assertEqual(grouped.age_group.tolist(),["Unknown","60+"])
        p.loc[0,"image_name"] = "c"
        with self.assertRaises(ValueError):
            prepare_groups(p,m)


if __name__ == "__main__":
    unittest.main()
