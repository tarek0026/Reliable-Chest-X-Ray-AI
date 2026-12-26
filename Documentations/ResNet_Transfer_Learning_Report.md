# ResNet50 Transfer Learning Report

## Scope

This report documents the ResNet transfer learning development and validation work for Milestone 2 of Reliable Chest X-Ray AI. It follows the project objective of binary classification on NIH ChestX-ray14 and the patient-wise split methodology described in the [project README](../README.md) and [dataset splitting documentation](data_splitting.md).

The results below are validation results only. The test split was not loaded or used. Final test evaluation and the shared five-model uncertainty and selective-referral comparison remain pending until the team freezes all model configurations.

## Data and split checks

The shared data folder contained the expected extracted images:

| Split | Metadata rows | Image files | Normal | Abnormal |
|---|---:|---:|---:|---:|
| Train | 14,000 | 14,000 | 7,000 | 7,000 |
| Validation | 3,000 | 3,000 | 1,500 | 1,500 |

Every image named in the train and validation metadata was present in its matching folder. No patient IDs overlapped between train and validation. The binary label is `0` for Normal and `1` for Abnormal.

## Model and training procedure

- **Architecture:** ResNet50 with ImageNet pretrained weights (`ResNet50_Weights.DEFAULT`).
- **Input:** RGB images transformed to `3 × 224 × 224` using the pretrained weights' image transform.
- **Training augmentation:** Random rotation up to 5 degrees. Validation data used the pretrained transform without augmentation.
- **Loss:** Cross-entropy over Normal and Abnormal classes.
- **Runtime:** Google Colab, PyTorch 2.14.1+cu130, Tesla T4 GPU.

Training used two stages:

1. **Classifier head:** The pretrained backbone was frozen and the new two-class classifier was trained for five epochs with AdamW, learning rate `1e-3`, and weight decay `1e-4`. The best validation AUROC was **0.7409** at epoch 5.
2. **Final-block fine tuning:** ResNet `layer4` and the classifier were trainable. AdamW used learning rates `1e-5` for `layer4` and `1e-4` for the classifier, with weight decay `1e-4`. Training stopped after two consecutive epochs without a new best validation AUROC. The best checkpoint was from epoch 1, with validation AUROC **0.7498**.

The final-block stage AUROC by epoch was 0.7498, 0.7478, and 0.7486. The best fine-tuned validation AUROC was a modest improvement over the head-only stage.

## Validation classification results

The selected checkpoint achieved AUROC **0.7498** and AUPRC **0.7263** on the validation set.

| Metric | Threshold 0.50 | Validation-selected threshold 0.3964 |
|---|---:|---:|
| Accuracy | 0.6947 | 0.6887 |
| Precision | 0.7036 | 0.6538 |
| Sensitivity | 0.6727 | 0.8020 |
| Specificity | 0.7167 | 0.5753 |
| F1 | 0.6878 | 0.7204 |

At threshold 0.50, the confusion matrix was TN=1,075, FP=425, FN=491, TP=1,009. The threshold of 0.3964 was selected by maximizing F1 on the validation set; its confusion matrix was TN=863, FP=637, FN=297, TP=1,203. The lower selected threshold increased sensitivity and F1 while reducing specificity. Because threshold selection and these metrics use the same validation split, threshold-based values are development results, not an independent performance estimate.

## Predictive entropy and selective referral

Binary predictive entropy was calculated from the model's abnormal-class probability `p` as:

`-p log(p) - (1-p) log(1-p)`

Cases with the highest entropy were referred first. Risk is the error rate among the retained cases, using the validation-selected classification threshold.

| Referred | Coverage retained | Referred cases | Retained cases | Retained errors | Risk |
|---:|---:|---:|---:|---:|---:|
| 10% | 90% | 300 | 2,700 | 783 | 0.2900 |
| 20% | 80% | 600 | 2,400 | 657 | 0.2737 |
| 30% | 70% | 900 | 2,100 | 537 | 0.2557 |

Retained-case risk decreased as the referral rate increased. This suggests predictive entropy ranked some validation errors toward higher uncertainty, while leaving substantial error among retained cases. The curve and these values are validation-only and do not establish performance on unseen patients.

## Reproducibility and limitations

- No random seed was set before training, so an exact retraining run may produce different weights and metrics.
- The NIH labels are automatically derived and may be noisy; Abnormal combines multiple findings.
- The validation split was used for checkpoint selection and threshold selection. Results may therefore be optimistic.
- No calibration analysis or confidence intervals are included in this report.
- The Colab run emitted DataLoader worker cleanup warnings, but the training loops completed and checkpoints were saved.
- Test predictions and shared evaluation across all five models are not included here. They should be generated only after the team freezes model configurations and evaluation settings.

## Saved artifacts

The checkpoint and validation artifacts are in the shared Drive folder `NIH_ChestXray/Models/ResNet_Transfer_Learning`:

- `resnet50_layer4_best.pth` — selected fine-tuned checkpoint.
- `resnet50_head_best.pth` — best head-only checkpoint.
- `resnet50_validation_threshold.json` — validation-selected threshold and criterion.
- `resnet_run_summary.json` and `resnet_training_history.csv` — configuration, metrics, and epoch history.
- `resnet_validation_predictions.csv` and `resnet_validation_referral_results.csv` — validation probabilities, predictions, and referral results.
- `resnet_validation_risk_coverage.png` — validation risk-coverage curve.
