# DenseNet-121 development

## Validation results

Open the [interactive report](Validation_Review.html) in a browser or [the review notebook](../evaluation_notebooks/06_Validation_Review.ipynb) in VS Code. The report is self-contained. The notebook reads the aggregate tables and figures in this folder. Neither needs access to Drive.

**DenseNet-121 identified 1,200 of 1,500 abnormal labels.** It also classified 634 of 1,500 normal images as abnormal at the maximum-F1 validation threshold of 0.365. The AUROC was 0.7561 (95% patient bootstrap CI 0.7372–0.7748), with average precision 0.7287.

![Classification errors and performance at the selected threshold](figures/densenet/03_errors.png)

## Run in VS Code on Windows

1. Open the project folder and [DenseNet notebook](../training_notebooks/04_DenseNet_Transfer_Learning.ipynb) in VS Code. Select **Chest X-Ray (VS Code GPU)** or the Python interpreter at `.venv-gpu\Scripts\python.exe`.
2. For new experiments or image checks, keep Google Drive for desktop running. The notebook detects `G:\My Drive\NIH_ChestXray\Training_Data` and `G:\My Drive\Training_Data`. Set `IMAGE_ROOT` if your folder is elsewhere.
3. Use **Run All** with both switches off to review the saved results. Set `CHECK_DRIVE = True` to check filenames, a sample from each split and a model forward pass. Verify that the device is CUDA.
4. Set `RUN_TRAINING = True` and run all cells to train. The initial batch size is 16. Reduce it if GPU memory runs low. The default seed is 42. Use the team's agreed seed list for repeated runs.

The notebook reads the local CSVs under `Data/splits/` and opens PNGs on demand from the mounted Drive. It prefers image folders and supports ZIP files if the folders are absent. Drive for desktop may cache image data locally. The notebook leaves the test split unopened.

## Local results

Each run uses the same UTC timestamp across the four output folders. The repository ignores generated results.

| Folder | Contents |
|---|---|
| `outputs/densenet/<timestamp>/seed_<seed>/` | Configuration, best checkpoint, epoch history and validation metrics |
| `outputs/predictions/<timestamp>/` | Validation predictions with image IDs and raw scores |
| `outputs/subgroup_analysis/<timestamp>/` | Validation summaries by age, sex and view |
| `outputs/statistical_reporting/<timestamp>/` | AUROC intervals and a seed summary for multi-seed runs |

## Recreate the kernel on another Windows computer

Use Python 3.13 and an NVIDIA GPU compatible with the CUDA 12.8 PyTorch wheels. Run these commands from the repository root in PowerShell if the kernel is missing.

```powershell
py -3.13 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-densenet.txt
.\.venv-gpu\Scripts\python.exe -m ipykernel install --user --name chest-xray-gpu --display-name "Chest X-Ray (VS Code GPU)"
```

## Experiment record

Each run starts from the same CheXpert-pretrained DenseNet-121 weights. The input is a normalized, center-cropped grayscale image resized to 224 × 224. The classifier uses global average pooling, 30% dropout and one linear output. The loss is binary cross-entropy with logits. AdamW uses weight decay 0.0001 and batch size 16.

The first two epochs update the head at 0.001. The next eight update the head at 0.0001 and the last dense block and normalization layer at 0.00001. Stop a stage after three epochs without improvement. Select the checkpoint by validation AUROC and select its operating point by maximum validation F1. Reuse that threshold across every subgroup.

| Seed | Best stage and epoch | Validation AUROC | Average precision | F1 | Threshold |
|---|---|---:|---:|---:|---:|
| 42 | fine tune 8 | 0.7561 | 0.7287 | 0.7199 | 0.3650 |
| 123 | fine tune 8 | 0.7559 | 0.7290 | 0.7188 | 0.3265 |
| 2026 | fine tune 8 | 0.7560 | 0.7281 | 0.7192 | 0.3796 |

![Training and validation history for seed 42](figures/densenet/01_learning.png)

The validation loss reached its minimum at fine-tuning epoch 6. AUROC continued to rise through fine-tuning epoch 8, which determined the selected checkpoint. Moving from the head-only stage to the selected checkpoint improved AUROC from 0.7516 to 0.7561.

![ROC and precision–recall curves](figures/densenet/02_curves.png)

The original seed 42 run moved from CPU to CUDA after 748 batches of the second epoch. Its checkpoint preserved the optimizer and remaining image order. The other runs use cached activations from the permanently frozen prefix on CUDA. The change of device and execution path can contribute to run variation. The original results are stored under `outputs/densenet/20261227T044116858552Z_gpu/seed_42/`. Use `best.pt` for that run. The earlier `head_results` folder records the intermediate classifier only.

The labels come from reports and the validation subset is deliberately balanced. The same split informed model selection and threshold tuning. These estimates are descriptive and do not establish clinical validity.
