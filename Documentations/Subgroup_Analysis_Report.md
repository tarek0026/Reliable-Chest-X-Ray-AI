# Subgroup performance on the NIH validation set

[Explore the results interactively](Validation_Review.html) · [Inspect the full table](validation_tables/all_groups.csv) · [Run the review notebook](../evaluation_notebooks/06_Validation_Review.ipynb)

## Cohort and operating points

All models use the same 3,000 validation images from 1,595 patients. Image names and binary labels were checked against the split metadata before grouping. The positive label is abnormal. Each model uses one validation threshold across all groups.

| Model | AUROC | 95% CI | AP | Sensitivity | Specificity | F1 | Threshold |
|---|---:|---|---:|---:|---:|---:|---:|
| GLINT-CXR | 0.8276 | 0.8118–0.8435 | 0.8022 | 86.4% | 63.5% | 0.7754 | 0.2800 |
| RBF SVM | 0.7625 | 0.7450–0.7806 | 0.7371 | 86.3% | 47.1% | 0.7213 | 0.3100 |
| ResNet-50 | 0.7590 | 0.7400–0.7782 | 0.7286 | 83.2% | 54.9% | 0.7290 | 0.2898 |
| Logistic regression | 0.7586 | 0.7399–0.7772 | 0.7312 | 82.5% | 52.5% | 0.7175 | 0.3570 |
| DenseNet-121 | 0.7561 | 0.7372–0.7748 | 0.7287 | 80.0% | 57.7% | 0.7199 | 0.3650 |

AP in the metric table means average precision. AP and PA in the subgroup analysis are acquisition views. All intervals in this report are patient-cluster bootstrap intervals for fixed checkpoints. The team used this validation split for model development. Final held-out performance is still unknown.

![Validation comparison](figures/densenet/06_comparison.png)

## DenseNet-121 findings

The seed 42 run used threshold 0.365 for every subgroup. A patient can appear in more than one row when different examinations fall into different groups.

| Variable | Group | Images | Patients | Normal | Abnormal | AUROC | 95% CI | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| View | AP | 1,161 | 592 | 503 | 658 | 0.730 | 0.697–0.761 | 88.9% | 39.4% |
| View | PA | 1,839 | 1,273 | 997 | 842 | 0.759 | 0.735–0.783 | 73.0% | 67.0% |
| Age | 1-17 | 160 | 86 | 81 | 79 | 0.754 | 0.646–0.834 | 77.2% | 64.2% |
| Age | 18-39 | 846 | 433 | 454 | 392 | 0.799 | 0.767–0.832 | 79.3% | 69.4% |
| Age | 40-59 | 1,292 | 730 | 667 | 625 | 0.752 | 0.723–0.779 | 78.9% | 57.0% |
| Age | 60+ | 702 | 378 | 298 | 404 | 0.685 | 0.644–0.728 | 82.9% | 39.9% |
| Sex | F | 1,296 | 683 | 650 | 646 | 0.749 | 0.718–0.778 | 79.3% | 56.6% |
| Sex | M | 1,704 | 912 | 850 | 854 | 0.762 | 0.737–0.785 | 80.6% | 58.6% |
| Brightness | High | 1,091 | 777 | 620 | 471 | 0.721 | 0.690–0.750 | 72.4% | 62.1% |
| Brightness | Low | 938 | 574 | 408 | 530 | 0.769 | 0.738–0.797 | 86.6% | 52.7% |
| Brightness | Medium | 971 | 646 | 472 | 499 | 0.760 | 0.727–0.792 | 80.2% | 56.4% |
| Contrast | High | 989 | 671 | 480 | 509 | 0.765 | 0.735–0.795 | 79.6% | 57.9% |
| Contrast | Low | 944 | 616 | 481 | 463 | 0.738 | 0.704–0.770 | 82.1% | 52.8% |
| Contrast | Medium | 1,067 | 750 | 539 | 528 | 0.761 | 0.729–0.791 | 78.6% | 62.0% |
| Sharpness | High | 991 | 614 | 476 | 515 | 0.733 | 0.701–0.762 | 82.7% | 47.5% |
| Sharpness | Low | 1,005 | 765 | 547 | 458 | 0.768 | 0.736–0.798 | 77.3% | 64.9% |
| Sharpness | Medium | 1,004 | 701 | 477 | 527 | 0.765 | 0.736–0.795 | 79.7% | 59.7% |

- **View.** AP sensitivity was 88.9% compared with 73.0% for PA. Specificity fell from 67.0% for PA to 39.4% for AP, so the AP group produced more false positives per normal image.
- **Age.** AUROC ranged from 0.685 for patients aged 60 or older to 0.799 at ages 18–39. Ages 1–17 contributed only 160 images from 86 patients. Age zero and missing or implausible values are classified as unknown.
- **Recorded sex.** AUROC was 0.749 for F and 0.762 for M. The intervals and sample composition matter when interpreting this small difference.

![View, age and sex groups](figures/densenet/04_groups.png)

## Image-quality groups

Brightness is mean grayscale intensity. Contrast is its population standard deviation. Sharpness is estimated using the variance of the OpenCV Laplacian with 64-bit output on the original grayscale PNG. We calculated both cutoffs separately for each measure on the 14,000 training images, then applied them unchanged to validation. The low and medium groups include their upper bounds.

| Measure | Lower tertile | Upper tertile | Observed validation AUROC range |
|---|---:|---:|---|
| Brightness | 114.261 | 132.408 | 0.721 (High) to 0.769 (Low) |
| Contrast | 54.059 | 65.257 | 0.738 (Low) to 0.765 (High) |
| Sharpness | 69.566 | 134.999 | 0.733 (High) to 0.768 (Low) |

We measured all 17,000 training and validation images. The 872 overlapping Phase 1 measurements agreed within 1.2 × 10⁻¹³. DenseNet sensitivity was 86.6% in the low-brightness group and 72.4% in the high-brightness group.

Image processing, acquisition view, patient characteristics and case mix can influence these measures. A higher Laplacian variance does not establish that an image has better clinical quality. Subgroup differences are descriptive and do not identify causes.

![Image quality](figures/densenet/05_quality.png)

## Comparison across subgroups

All five models had higher AUROC on PA images than on AP images. Each model also recorded its lowest age-group AUROC in patients aged 60 or older and its highest at ages 18–39. For DenseNet, the difference between those two age groups was 0.114.

GLINT-CXR had the highest observed AUROC in each of the 17 groups. The heatmap compares point estimates. The individual confidence intervals do not measure the uncertainty in a difference between models.

![Comparison heatmap](figures/densenet/07_heatmap.png)

### Input provenance

- Logistic regression and the RBF SVM use the team's embeddings-only fitted pipelines from commit `a914c15`. We reconstructed the frozen CheXpert embeddings with the Phase 1 feature extraction method. The SVM margin uses its stored temperature of 0.444052 before applying the threshold. The saved SVM validation AUROC and the reproduced value agree within 0.001.
- GLINT-CXR uses the team's partially fine-tuned checkpoint. The local reconstruction reached AUROC 0.827650 against the saved 0.827747. The threshold of 0.28 comes from the checkpoint filename. Confirm it before final evaluation. Threshold choice changes the confusion counts and F1, while AUROC and average precision use the full score ranking.
- ResNet-50 uses the team's 512-pixel CSV with its saved 0.289795 threshold. The seed was unavailable for that export. The team also has a 224-pixel experiment. The team should confirm its final variant before test evaluation.
- DenseNet uses the primary seed 42 and the classifier trained on this project’s patient-separated split.

The available models use different preprocessing and score scales. Record the final operating points before evaluating the test set. Each group and its pointwise 95% intervals are available in the [aggregate results](validation_tables/all_groups.csv).
