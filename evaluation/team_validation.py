"""Generate validation-only inputs from the team's embeddings-only checkpoints and ResNet export."""
from pathlib import Path
import io
import subprocess
import numpy as np
import pandas as pd
from joblib.numpy_pickle import NumpyUnpickler
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import normalize
import json
import torch
import torchxrayvision as xrv
import argparse


ROOT = Path(__file__).resolve().parents[1]
REF = "a914c15f433c315199446187454f6aa1c9cb4e79"

class TeamReader(NumpyUnpickler):
    """Limit loading to the numerical data and estimators in the reviewed team pipelines."""
    def find_class(self, module, name):
        if (module, name) not in {
            ("numpy", "dtype"), ("numpy", "ndarray"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
            ("numpy.core.multiarray", "scalar"), ("joblib.numpy_pickle", "NumpyArrayWrapper"),
            ("sklearn.pipeline", "Pipeline"), ("sklearn.preprocessing._data", "StandardScaler"),
            ("sklearn.preprocessing._data", "Normalizer"), ("sklearn.svm._classes", "LinearSVC"),
            ("sklearn.linear_model._logistic", "LogisticRegression"),
            ("sklearn.kernel_approximation", "Nystroem"),
        }:
            raise ValueError(f"Unexpected checkpoint component {module}.{name}")
        return super().find_class(module, name)


def bundle(filename):
    contents = subprocess.check_output(["git","show",f"{REF}:models/{filename}"],cwd=ROOT)
    return TeamReader(filename, io.BytesIO(contents), True).load()

@torch.no_grad()
def embeddings(df):
    directory = ROOT / "outputs/densenet/frozen_chex224"
    assert pd.read_csv(directory / "validation.csv").image_name.tolist() == df.image_name.tolist()
    blocks = np.load(directory / "validation.npy", mmap_mode="r")
    net = xrv.models.DenseNet(weights="densenet121-res224-chex").eval().cuda()
    tail = net.features[-2:]
    features = []
    for start in range(0, len(blocks), 16):
        x = torch.tensor(blocks[start:start+16],device="cuda")
        features.append(tail(x).relu().mean((2,3)).cpu().numpy())
    return np.vstack(features)


def main(drive):
    out = ROOT / "outputs/predictions/team_validation"
    out.mkdir(exist_ok=True, parents=True)
    val = pd.read_csv(ROOT / "Data/splits/validation_metadata.csv")
    resnet = drive / "Models/ResNet_Transfer_Learning_512"
    config = json.loads((resnet/"resnet512_validation_metrics.json").read_text())
    res = pd.read_csv(resnet/"resnet512_validation_predictions.csv")
    res = val[["image_name","label","patient_id"]].merge(res, on=["image_name","label","patient_id"],validate="one_to_one")
    assert len(res) == len(val)
    def save(name, prob, threshold, expected=None):
        df = val[["image_name","label"]].copy()
        df["prob_uncalibrated"] = prob
        df["optimal_threshold"] = threshold
        auc = roc_auc_score(val.label, prob)
        print(name, "validation AUROC", auc, "threshold", threshold)
        if expected and abs(auc - expected) > .001:
            raise ValueError(f"{name} AUROC differs from the recorded team metric")
        df.to_csv(out / f"{name}_validation.csv",index=False)

    cutoff = config["at_validation_f1_threshold"]["threshold"]
    assert ((res.probability_abnormal >= cutoff) == res.prediction_at_best_f1_threshold).all()
    save("resnet512",res.probability_abnormal,cutoff,config["validation_auroc"])
    X = embeddings(val).astype(np.float64)
    lr = bundle("logistic_regression_embeddings_only_threshold_0.357.pkl")
    scaler, linear = (item for _,item in lr["model"].steps)
    # Use fitted coefficients directly so no estimator is refit on validation.
    z = (X - scaler.mean_) / scaler.scale_
    save("logistic",expit((z @ linear.coef_.T + linear.intercept_).ravel()),lr["threshold"])
    svm = bundle("svm_rbf_embeddings_threshold_0.310.pkl")
    _, mapper, linear = (item for _,item in svm["model"].steps)
    phi = rbf_kernel(normalize(X),mapper.components_,gamma=mapper.gamma) @ mapper.normalization_.T
    margin = (phi @ linear.coef_.T + linear.intercept_).ravel()
    save("svm",expit(margin/svm["temperature"]),svm["threshold"],.7624)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive",type=Path,default=Path("G:/My Drive/NIH_ChestXray"))
    main(parser.parse_args().drive)
