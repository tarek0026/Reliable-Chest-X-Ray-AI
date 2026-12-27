# Statistical reporting

[Validation intervals](validation_tables/all_models.csv) · [Subgroup results](validation_tables/all_groups.csv) · [Training seed summary](validation_tables/seed_summary.csv)

## Patient sampling

The unit of prediction is the image. The resampling unit is the patient. For each model and group, each of 2,000 bootstrap draws samples the same number of patient IDs with replacement. A repeated selection contributes every corresponding image again. We recompute each metric with these multiplicities and take the 2.5th and 97.5th percentiles of valid draws. The bootstrap uses random seed 42 independently of the model training seed.

These pointwise intervals describe sampling variation for a fixed model, split and operating point. They exclude uncertainty in model selection, threshold choice and the original disease-aware sample design. AUROC receives half credit for ties. Average precision uses stepwise precision–recall integration. A draw that lacks either class cannot estimate AUROC. Results are descriptive across many subgroups and do not constitute formal tests of between-model differences.

## DenseNet validation intervals, seed 42

| Metric | Estimate | 95% patient bootstrap CI |
|---|---:|---:|
| AUROC | 0.7561 | 0.7372–0.7748 |
| Average precision | 0.7287 | 0.7009–0.7569 |
| F1 | 0.7199 | 0.6982–0.7399 |
| Sensitivity | 0.8000 | 0.7741–0.8246 |
| Specificity | 0.5773 | 0.5451–0.6069 |
| Accuracy | 0.6887 | 0.6710–0.7065 |

## Variation across independent training seeds

The split, preprocessing, learning rates and model-selection rules stay fixed. Seed 42 includes a CPU-to-CUDA migration. Seeds 123 and 2026 start on CUDA, with a cached frozen feature extractor. The last dense block and head are trained independently in every run. These implementation differences may also affect variability.

| Seed | AUROC | Average precision | F1 | Sensitivity | Specificity | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.7561 | 0.7287 | 0.7199 | 0.8000 | 0.5773 | 0.6887 |
| 123 | 0.7559 | 0.7290 | 0.7188 | 0.8553 | 0.4753 | 0.6653 |
| 2026 | 0.7560 | 0.7281 | 0.7192 | 0.8033 | 0.5693 | 0.6863 |
| **Mean ± SD** | 0.7560 ± 0.0001 | 0.7286 ± 0.0004 | 0.7193 ± 0.0005 | 0.8196 ± 0.0310 | 0.5407 ± 0.0567 | 0.6801 ± 0.0129 |

![Model training variability](figures/densenet/08_seeds.png)

AUROC changed by less than 0.0003 across runs. The selected threshold moved from 0.3265 to 0.3796. Sensitivity ranged from 80.0% to 85.5%, while specificity ranged from 47.5% to 57.7%. Ranking was stable, but the operating point mattered for the balance of false positives and false negatives.

The standard deviation uses a sample denominator of two for three DenseNet runs. Each of the four other model families has one available checkpoint, so its across-seed SD is undefined. More predictions from independently trained checkpoints are needed to estimate that quantity. A blank seed on the ResNet export means its training seed was unavailable.

## Reproduction

From the project root, the saved [review notebook](../evaluation_notebooks/06_Validation_Review.ipynb) and [standalone report](Validation_Review.html) run without image files. For a fresh analysis, use the GPU environment in [DenseNet development](DenseNet_Report.md) and the team's shared Drive.

1. Run `python -m evaluation.prepare_validation` to measure quality and generate frozen feature maps once. Keep the Drive folders available. The cache can be resumed at the last recorded batch. Discard it before changing the pretrained weights, image source or preprocessing.
2. Use the seed 42 prediction file and training history from the original run. For a different run ID, update `RUN` in `evaluation/validation_results.py`. Run `python training_notebooks/repeat_densenet.py` for the other two DenseNet seeds.
3. Run `python -m evaluation.team_validation` with the team's main-branch commit available locally, then `python -m evaluation.glint_validation` with the saved GLINT checkpoint. These scripts recreate validation scores. The ResNet export is read directly.
4. Run `python -m evaluation.report` to compute group tables, figures and the self-contained report. Run `python -m unittest discover -s tests -v` for the scoring checks.

## Shared evaluation handoff

To evaluate additional team runs, use `python -m evaluation.shared_evaluation manifest.csv quality.csv outputs/statistical_reporting/team --split validation`. The manifest takes one row per model and seed with columns `model,seed,path,probability_column,validation_threshold`. Paths are relative to the manifest. Include the score column on the same scale as the selected threshold. Prediction rows need `image_name`, `label` and the selected score. The quality CSV needs `image_name`, `brightness_mean`, `contrast_std` and `laplacian_variance`. The script applies the saved training cutoffs. Only after the team freezes all settings should it use the test split and the corresponding final prediction files.
