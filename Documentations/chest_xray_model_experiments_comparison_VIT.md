# Chest X-ray Classification --- Model Experiments & Comparative Evaluation

> **Scope:** This report documents the model experiments conducted for
> the Chest X-ray Classification project, excluding the DenseNet +
> Logistic Regression baseline as requested.
>
> **Important reporting rule:** Only metrics that were explicitly
> available in the experiment records are reported as measured results.
> Missing values are marked **Not available in the recorded output**
> rather than estimated. Published benchmark results and model-card
> claims are not mixed with this project's validation results.

## 1. Project task and evaluation setup

The task is binary chest X-ray classification:

-   **Normal:** class `0`
-   **Abnormal:** class `1`

The recorded split contains approximately:

-   **Training:** 14,000 images
-   **Validation:** 3,000 images

The validation set was used repeatedly during model development, model
comparison, checkpoint selection, and threshold tuning. Therefore, the
results below should be interpreted as **development/validation
results**, not as an unbiased final test result.

### Metrics

-   **Accuracy:** fraction of all predictions that are correct.
-   **Precision (Abnormal):** among images predicted as Abnormal, the
    fraction that are truly Abnormal.
-   **Recall / Sensitivity (Abnormal):** among truly Abnormal images,
    the fraction detected by the model.
-   **F1-score:** harmonic mean of precision and recall.
-   **AUROC:** ranking/discrimination performance across thresholds.
-   **AUPRC:** precision-recall ranking performance across thresholds;
    particularly informative when class balance is unequal.

A threshold changes the final binary predictions and therefore affects
accuracy, precision, recall, specificity, and F1. AUROC and AUPRC are
ranking metrics and do not depend on selecting one fixed classification
threshold.

------------------------------------------------------------------------

## 2. Summary of experiments

The table below separates measured project results from values that were
not present in the recorded output.

  ---------------------------------------------------------------------------------------------------------------------
  Model /        Training approach           Accuracy    Precision      Recall /           F1        AUROC        AUPRC
  experiment                                            (Abnormal)   Sensitivity   (Abnormal)              
  -------------- ----------------------- ------------ ------------ ------------- ------------ ------------ ------------
  SwinV2-Tiny    Full fine-tuning;             0.7160       0.7285        0.6887       0.7080       0.7803       0.7590
                 Window-8, 256 × 256                                                                       

  BioViL-T       Pretrained model                 Not          Not Not available          Not   \~0.8054\*   \~0.7785\*
                 evaluation/experiment      available    available                  available              
                 discussed                                                                                 

  GLINT-CXR ---  Partial fine-tuning;          0.7547       0.7510        0.7620       0.7565   **0.8277**   **0.8024**
  checkpoint,    last 4 Transformer                                                                        
  Epoch 2        blocks + classification                                                                   
                 head                                                                                      

  GLINT-CXR ---  Same Epoch 2                  0.7500       0.7036    **0.8640**   **0.7756**       0.8277       0.8024
  threshold 0.28 checkpoint; threshold                                                                     
                 selected by maximum                                                                       
                 validation F1                                                                             

  GLINT-CXR ---  Same Epoch 2              **0.7553**   **0.7623**        0.7420       0.7520       0.8277       0.8024
  threshold 0.54 checkpoint; Youden's J                                                                    
                 threshold                                                                                 

  GLINT-CXR v2   Separate GLINT run          \~0.7550          Not Not available       0.7704       0.8271       0.8021
                                                         available                                         

  DINOv2-Small   Full fine-tuning; 448 ×          Not          Not Not available     0.7240\*      0.77645      0.75405
  V1             448                        available    available                                         

  DINOv2-Small   Partial fine-tuning;             Not          Not Not available     0.7151\*      0.77816      0.75228
  V2             first 8 blocks frozen,     available    available                                         
                 last 4 trainable                                                                          

  DINOv2-Small   Full fine-tuning                 Not          Not Not available     0.7220\*      0.77663      0.75041
  V3                                        available    available                                         

  DINOv2-Small   LoRA; q_proj and                 Not          Not Not available     0.7137\*      0.77614      0.75180
  V4             v_proj, r=8, alpha=16,     available    available                                         
                 dropout=0.1                                                                               

  MedViT-Small   ImageNet-1K pretrained      0.6830\*          Not Not available     0.6588\*       0.7547       0.7222
                 checkpoint; project                     available                                         
                 fine-tuning                                                                               

  RF-DETR Small  Partial fine-tuning;          0.5000       0.5000        1.0000       0.6667       0.5000       0.5000
                 last 4 Transformer                                                                        
                 blocks trainable                                                                          

  RF-DETR Large  Partial fine-tuning;             Not          Not Not available     0.7324\*       0.7801       0.7543
                 RF-DETR configuration      available    available                                         
                 with DINOv2-Small                                                                         
                 encoder                                                                                   
  ---------------------------------------------------------------------------------------------------------------------

\* **Metric qualification:**\
- BioViL-T values are approximate values present in the prior experiment
summary; the exact classification report and exact
accuracy/precision/recall were not available in the retrieved record.
They should be verified against the original notebook before publication
as definitive project results. - GLINT-CXR Epoch 2 F1 (0.7565) is the
checkpoint's standard validation result at its original evaluation
threshold. The 0.7756 F1 is the result after selecting threshold 0.28 on
the same validation predictions. - DINOv2 F1 values are the best
recorded F1@0.5 for the respective runs; they are not necessarily from
the epoch that achieved the best AUROC/AUPRC. - MedViT values are from
the recorded early training output (epochs 1--8): accuracy and F1 at
threshold 0.5 were best at epoch 1; AUROC was best at epoch 6; AUPRC was
best at epoch 2. These are not all from one common checkpoint. - RF-DETR
Large best F1, AUROC, and AUPRC were recorded at different epochs. The
best AUROC was at epoch 5, best AUPRC at epoch 6, and best F1@0.5 at
epoch 3.

------------------------------------------------------------------------

## 3. Experiment details

### 3.1 SwinV2-Tiny

**Approach:** Full fine-tuning of SwinV2-Tiny using Window-8
configuration at 256 × 256 resolution.

**Best recorded validation epoch:** Epoch 4. Training early-stopped
around epoch 7/8.

  Metric        Result
  ----------- --------
  Accuracy      0.7160
  Precision     0.7285
  Recall        0.6887
  F1-score      0.7080
  AUROC         0.7803
  AUPRC         0.7590

**Observation:** SwinV2-Tiny provided a reasonable baseline among
Transformer-based image models, but its recorded AUROC and AUPRC were
below GLINT-CXR.

### 3.2 BioViL-T

BioViL-T was considered/evaluated as a medical vision-language
pretrained model. The available notes describe a ResNet-50 visual
encoder combined with Transformer-based components and MIMIC-CXR
pretraining.

Approximate metrics preserved in the experiment summary:

  Metric                              Recorded value
  ---------- ---------------------------------------
  F1-score                                  \~0.7347
  AUROC                                     \~0.8054
  AUPRC                                     \~0.7785
  Accuracy     Not available in the retrieved record

**Observation:** The available AUROC/AUPRC values are below GLINT-CXR's
recorded ranking metrics. The exact notebook output should be checked
before treating these approximate values as final.

### 3.3 GLINT-CXR --- Partial Fine-Tuning

**Base model:** `Deepnoid/GLINT-CXR`\
**Vision encoder used in the recorded experiment:** DINOv3 ViT-L/16\
**Fine-tuning:** last 4 Transformer blocks and the classification head
were trainable.\
**Input resolution:** 1024 × 1024.\
**Checkpoint selected:** Epoch 2.

The checkpoint was verified to contain:

-   `epoch`
-   `model_state_dict`
-   `optimizer_state_dict`
-   `val_metrics`
-   `model_id`
-   `num_unfrozen_blocks`
-   `block_stack_name`
-   `hidden_size`
-   `class_mapping`

#### Checkpoint validation metrics (Epoch 2)

  Metric            Result
  ----------- ------------
  Loss              0.5258
  Accuracy          0.7547
  Precision         0.7510
  Recall            0.7620
  F1-score          0.7565
  AUROC         **0.8277**
  AUPRC         **0.8024**

#### Threshold optimization

The same checkpoint's 3,000 validation predictions were evaluated at
different thresholds.

**Maximum-F1 threshold: 0.28**

  Metric              Result
  ------------- ------------
  Accuracy            0.7500
  Precision           0.7036
  Sensitivity     **0.8640**
  Specificity         0.6360
  F1-score        **0.7756**
  TN                     954
  FP                     546
  FN                     204
  TP                   1,296

**Youden's J threshold: 0.54**

  Metric              Result
  ------------- ------------
  Accuracy        **0.7553**
  Precision       **0.7623**
  Sensitivity         0.7420
  Specificity     **0.7687**
  F1-score            0.7520
  Youden's J          0.5107
  TN                   1,153
  FP                     347
  FN                     387
  TP                   1,113

**Interpretation:** Threshold 0.28 maximized validation F1 and
sensitivity, while threshold 0.54 produced a more balanced
sensitivity/specificity profile and slightly higher accuracy. Threshold
0.28 is a validation-selected operating point, not a clinically
validated threshold.

### 3.4 GLINT-CXR v2

A separate GLINT-CXR run produced the following recorded results:

  Metric        Result
  ---------- ---------
  Accuracy     \~0.755
  F1-score      0.7704
  AUROC         0.8271
  AUPRC         0.8021

**Observation:** GLINT-CXR v2 had a slightly higher recorded F1 than the
original checkpoint's default-threshold F1, but slightly lower AUROC and
AUPRC. It does not dominate the original GLINT run across every metric.
The threshold and exact epoch associated with the v2 F1 should be
confirmed from its original output.

### 3.5 DINOv2-Small experiments

The official `facebook/dinov2-small` backbone (ViT-S/14) was tested
using multiple fine-tuning strategies.

#### V1 --- Full fine-tuning

-   Resolution: 448 × 448
-   All 12 Transformer blocks trainable
-   Batch size: 4
-   Gradient accumulation: 4
-   Effective batch size: 16
-   Training duration: 10 epochs
-   Runtime: approximately 70.86 minutes

  Metric                           Best recorded result
  ------------- ---------------------------------------
  Best AUROC                          0.77645 (Epoch 6)
  Best AUPRC                          0.75405 (Epoch 6)
  Best F1@0.5                         0.72404 (Epoch 9)
  Accuracy        Not available in the retrieved record

Checkpoint: `experiments/dinov2_small_448/best_dinov2_small_448.pt`

#### V2 --- Partial fine-tuning

-   First 8 Transformer blocks frozen
-   Last 4 Transformer blocks and classifier trainable
-   Early stopping at Epoch 4

  Metric                           Best recorded result
  ------------- ---------------------------------------
  Best AUROC                          0.77816 (Epoch 1)
  Best AUPRC                                    0.75228
  Best F1@0.5                         0.71514 (Epoch 2)
  Accuracy        Not available in the retrieved record

**Observation:** Partial fine-tuning did not establish a clear
improvement over V1.

#### V3 --- Full fine-tuning

-   All 12 Transformer blocks trainable
-   Signs of overfitting were observed

  Metric                           Best recorded result
  ------------- ---------------------------------------
  Best AUROC                          0.77663 (Epoch 1)
  Best AUPRC                          0.75041 (Epoch 1)
  Best F1@0.5                         0.72204 (Epoch 1)
  Accuracy        Not available in the retrieved record

#### V4 --- LoRA

-   LoRA applied to `q_proj` and `v_proj`
-   Rank: 8
-   Alpha: 16
-   Dropout: 0.1
-   Metrics preserved through Epoch 3 in the available record

  Metric                           Best recorded result
  ------------- ---------------------------------------
  Best AUROC                          0.77614 (Epoch 1)
  Best AUPRC                          0.75180 (Epoch 2)
  Best F1@0.5                         0.71367 (Epoch 2)
  Accuracy        Not available in the retrieved record

**Overall DINOv2 observation:** The four DINOv2-Small strategies
produced similar validation ranking performance, with AUROC around
0.776--0.778. None surpassed GLINT-CXR's recorded AUROC of 0.8277 or
AUPRC of 0.8024.

### 3.6 MedViT-Small

An ImageNet-1K pretrained MedViT-Small checkpoint was loaded
successfully; all 830 backbone tensors were loaded. The recorded project
training output covered epochs 1--8.

  Metric           Best recorded result
  -------------- ----------------------
  Accuracy@0.5         0.6830 (Epoch 1)
  F1@0.5               0.6588 (Epoch 1)
  AUROC                0.7547 (Epoch 6)
  AUPRC                0.7222 (Epoch 2)

**Observation:** MedViT-Small's recorded validation results were below
the other leading Transformer-based experiments. The best values above
came from different epochs and should not be presented as one single
checkpoint's combined score.

### 3.7 RF-DETR

#### RF-DETR Small

The recorded validation output showed:

  Metric        Result
  ----------- --------
  Accuracy      0.5000
  Precision     0.5000
  Recall        1.0000
  F1-score      0.6667
  AUROC         0.5000
  AUPRC         0.5000

The model was effectively predicting the Abnormal class for nearly/all
validation examples, producing 100% recall but no useful class
discrimination. This is a degenerate result and should not be
interpreted as strong performance.

Recorded configuration included 14,000 training and 3,000 validation
images, batch size 4, gradient accumulation 2 (effective batch size 8),
backbone learning rate 1e-5, classifier learning rate 1e-4, dropout 0.3,
weight decay 0.01, and the last 4 Transformer blocks trainable.

#### RF-DETR Large

Important architecture clarification: despite the RF-DETR Large
experiment name, the recorded configuration used a
`dinov2_windowed_small` encoder with hidden size 384 and 12 Transformer
blocks. The final four blocks (indices 8--11) were trainable.

  Metric                                      Best recorded result
  ------------------------ ---------------------------------------
  Best AUROC                                      0.7801 (Epoch 5)
  Best AUPRC                                      0.7543 (Epoch 6)
  Best F1@0.5                                     0.7324 (Epoch 3)
  Lowest validation loss                          0.5746 (Epoch 4)
  Accuracy                   Not available in the retrieved record

Training loss continued to decrease while validation loss increased from
around Epoch 5 onward, suggesting possible overfitting.

------------------------------------------------------------------------

## 4. Comparative analysis

### 4.1 Ranking by recorded AUROC

    Rank Model / run                  AUROC
  ------ --------------------- ------------
       1 GLINT-CXR (Epoch 2)     **0.8277**
       2 GLINT-CXR v2                0.8271
       3 BioViL-T\*                \~0.8054
       4 RF-DETR Large               0.7801
       5 SwinV2-Tiny                 0.7803
       6 DINOv2-Small V2            0.77816
       7 DINOv2-Small V3            0.77663
       8 DINOv2-Small V1            0.77645
       9 DINOv2-Small V4            0.77614
      10 MedViT-Small                0.7547
      11 RF-DETR Small               0.5000

\*BioViL-T's value is approximate and should be verified. RF-DETR Large
and SwinV2-Tiny are close; their order is based on the exact recorded
AUROC values.

### 4.2 Ranking by recorded AUPRC

    Rank Model / run                  AUPRC
  ------ --------------------- ------------
       1 GLINT-CXR (Epoch 2)     **0.8024**
       2 GLINT-CXR v2                0.8021
       3 BioViL-T\*                \~0.7785
       4 SwinV2-Tiny                 0.7590
       5 RF-DETR Large               0.7543
       6 DINOv2-Small V1            0.75405
       7 DINOv2-Small V2            0.75228
       8 DINOv2-Small V4            0.75180
       9 DINOv2-Small V3            0.75041
      10 MedViT-Small                0.7222
      11 RF-DETR Small               0.5000

\*BioViL-T's value is approximate and should be verified.

### 4.3 Why GLINT-CXR is the current leading model

Based on the recorded project validation results, GLINT-CXR is the
strongest overall experiment because:

1.  It achieved the highest recorded AUROC: **0.8277**.
2.  It achieved the highest recorded AUPRC: **0.8024**.
3.  Its Epoch 2 checkpoint produced a default-threshold F1 of
    **0.7565**.
4.  Threshold optimization on the same validation predictions increased
    F1 to **0.7756** at threshold **0.28**, with sensitivity of
    **0.8640**.
5.  GLINT-CXR v2 was close, but its recorded AUROC/AUPRC were marginally
    lower.

This conclusion is based on the currently available validation outputs.
It is not a claim of proven clinical superiority or independent test-set
superiority.

------------------------------------------------------------------------

## 5. Important limitations and reporting notes

1.  **Repeated validation use:** The 3,000-image validation set was used
    across multiple experiments and threshold searches. This can lead to
    selection bias and optimistic estimates.
2.  **Independent test set required:** The final selected model and
    threshold should be evaluated once on an untouched test set.
3.  **Threshold selection:** Threshold 0.28 was selected to maximize F1
    on validation data. It is not a clinically approved threshold.
4.  **Metric availability:** Some original classification reports were
    not available in the retrieved experiment record. Missing values
    have intentionally not been inferred.
5.  **Different best epochs:** For some experiments, best AUROC, AUPRC,
    and F1 occurred at different epochs. These metrics should not be
    combined as though they came from one checkpoint.
6.  **Pretraining and data provenance:** The pretraining datasets and
    checkpoint provenance should be documented for each model. A model's
    use in this project does not by itself establish that its
    pretraining data meet every dataset-exclusion requirement.
7.  **Research use:** This project is an academic machine-learning
    experiment, not a standalone diagnostic system.

------------------------------------------------------------------------

## 6. Current conclusion

Among the recorded experiments excluding DenseNet + Logistic Regression,
**GLINT-CXR is the current best-performing model on the validation
set**, particularly in terms of AUROC and AUPRC.

The selected GLINT-CXR Epoch 2 checkpoint achieved:

-   **AUROC:** 0.8277
-   **AUPRC:** 0.8024
-   **Accuracy at the original evaluation threshold:** 0.7547
-   **F1 at the original evaluation threshold:** 0.7565
-   **Best validation F1 after threshold optimization:** 0.7756 at
    threshold 0.28

The next step is to freeze the model and its preprocessing
configuration, document the exact inference procedure, and evaluate on
an independent test set that has not been used for model selection or
threshold optimization.

------------------------------------------------------------------------

## 7. Artifacts

### GLINT-CXR checkpoint

Google Drive checkpoint path recorded during the experiment:

`Reliable-Chest-X-Ray-AI/checkpoints/glint_cxr_partial_finetuning_best.pt`

Add the shareable Google Drive URL here:

`[PASTE GOOGLE DRIVE SHARE LINK]`

### Threshold analysis

`Reliable-Chest-X-Ray-AI/checkpoints/glint_cxr_threshold_analysis.csv`

This CSV contains the threshold sweep and associated validation metrics.
