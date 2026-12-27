# ResNet Transfer Learning Task

The executable notebook is [02_ResNet_Transfer_Learning.ipynb](../../../training_notebooks/02_ResNet_Transfer_Learning.ipynb). It uses the NIH Chest X-ray Drive folder, pinned train and validation metadata, and a patient-wise split. The model is a binary classifier (Normal=0, Abnormal=1).

The notebook selects the best fine-tuned ResNet-50 checkpoint by validation AUROC. Its final save cell keeps one selected checkpoint and the generated validation report together in the Drive model folder, and downloads the report for local storage in this folder.

The report records the run configuration, training history, validation metrics, selected threshold, referral analysis, and limitations. The test split remains unused during development. Run-specific numbers require a full Colab run with the connected Drive data and GPU runtime.
