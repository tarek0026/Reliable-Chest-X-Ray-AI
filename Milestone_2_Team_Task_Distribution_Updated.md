# Milestone 2 -- Team Task Distribution

## 1. General Instructions

1.  All team members must work with the **same dataset** and the same
    **patient-wise Train / Validation / Test splits**.
2.  **Train Set:** Used for model training only.
3.  **Validation Set:** Used for hyperparameter tuning, model selection,
    checkpoint selection, classification-threshold selection, and
    calibration.
4.  **Test Set:** Must remain untouched during development. It will be
    used only for the final evaluation after all models and
    configurations have been finalized.
5.  Each team member must save their trained model, configuration, and
    prediction results.
6.  All five models must follow the same evaluation protocol to ensure a
    fair comparison.
7.  Do not use the Test Set to make development decisions or adjust any
    model settings.
8.  Each team member is responsible for selecting the optimal classification threshold for their assigned model(s) using the Validation Set, based on the same predefined criterion (e.g., maximizing F1-score).
- The selected threshold must be documented and frozen before final Test Set evaluation.

## 2. Git Branch Assignment

Each team member must work only on their assigned Git branch. Do not
commit or push directly to `main`, and do not work on another team
member's branch without coordination.

  Team Member   Assigned Model                   Git Branch
  ------------- -------------------------------- -------------------------------
  Tarek         Logistic Regression              `feature/logistic-regression`
  Tarek         Small Vision Transformer (ViT)   `feature/vit`
  Ahmed         SVM                              `feature/svm`
  BOLA          ResNet                           `feature/resnet`
  Mostafa       DenseNet                         `feature/densenet`

### Git Workflow

1.  Checkout your assigned branch before starting work.
2.  Commit your changes regularly with clear commit messages.
3.  Push your changes to your assigned remote branch.
4.  When your work is ready, open a Pull Request from your branch into
    `main`.
5.  Do not merge your Pull Request until the changes have been reviewed
    and checked.
6.  Coordinate with the team before making changes that affect shared
    files or another member's work.

## 3. Project Links

  --------------------------------------------------------------------------------------------------------------------------------
  Resource          Link
  ----------------- --------------------------------------------------------------------------------------------------------------
  **Dataset --      [Open Dataset Folder](https://drive.google.com/drive/folders/1OwftdnnUp5VHaDXI9i2Qa8K9O_lJdytx?usp=sharing)
  Processed         
  Images**          

  **Data Integrity  [Open Data Integrity
  Issues &          Sheet](https://docs.google.com/spreadsheets/d/1FCHOvv6DD9_Dfj5eEoo5BQJgWgh1DLopR0cLG94Y6sg/edit?usp=sharing)
  Actions**         

  **Pretrained      [Open Embeddings Folder](https://drive.google.com/drive/folders/1ZZmQl_Bizu0KJR9TmoYZDjth4Xrnf16K)
  Embeddings        
  (Ahmed)**         
  --------------------------------------------------------------------------------------------------------------------------------

## 4. Individual Tasks

### Tarek

**Model Development** - Implement **Logistic Regression on Pretrained
Embeddings**. - Implement **Small Vision Transformer (ViT)**.

**Shared Evaluation -- All Five Models** - Calculate AUROC and AUPRC. -
Calculate Sensitivity, Specificity, Precision, and F1-score. - Generate
Confusion Matrices. - Prepare the final classification-performance
comparison across all five models.

### Ahmed

**Model Development** - Implement **SVM on Pretrained Embeddings**. -
Use the provided pretrained embeddings.

**Shared Evaluation -- All Five Models** - Generate Reliability
Diagrams. - Calculate Brier Score and Expected Calibration Error
(ECE). - Apply Temperature Scaling. - Compare calibration results before
and after Temperature Scaling.

### BOLA

**Model Development** - Implement **ResNet Transfer Learning**. - Train
and optimize the model using the Train and Validation Sets.

**Shared Evaluation -- All Five Models** - Perform uncertainty
estimation using Predictive Entropy or Monte Carlo Dropout. - Generate
Risk-Coverage Curves. - Evaluate selective referral at 10%, 20%, and 30%
referral rates.

### Mostafa

**Model Development** - Implement **DenseNet Transfer Learning**. -
Train and optimize the model using the Train and Validation Sets.

**Shared Evaluation -- All Five Models** - Perform subgroup analysis
for: - AP vs. PA views. - Different age groups. - Sex groups. -
Image-quality groups. - Prepare statistical reporting using: -
Confidence Intervals. - Repeated-seed results.

## 5. Final Deliverables

Each team member must provide:

-   Trained model/checkpoint.
-   Best model configuration and hyperparameters.
-   Validation results.
-   Test predictions in the agreed unified format.
-   Outputs and results for their assigned shared-evaluation tasks.

## 6. Final Evaluation Protocol

1.  Complete model development and all tuning using the Train and
    Validation Sets.
2.  Finalize and freeze all model configurations and evaluation
    settings.
3.  Generate predictions on the Test Set only after the models are
    finalized.
4.  Run the shared evaluation tasks using the final Test Set
    predictions.
5.  Combine the results into one final comparison report.

> **Important:** Shared Evaluation tasks apply to **all five models**,
> not only the model developed by the person responsible for that
> evaluation task. The Test Set must not be used for tuning, threshold
> selection, or calibration fitting.
