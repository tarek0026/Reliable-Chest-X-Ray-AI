"""Recreate named, ordered validation probabilities from the team's GLINT-CXR checkpoint."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import time
import io
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

ROOT = Path(__file__).resolve().parents[1]


def decode(source):
    with Image.open(source) as im:
        if im.size != (1024, 1024):
            im = im.resize((1024,1024), Image.Resampling.BILINEAR)
        return np.asarray(im.convert("RGB"))


def read(path):
    for attempt in range(6):
        try:
            return decode(path)
        except OSError:
            if attempt < 5:
                time.sleep(2**attempt)
    # Same split on the team's Drive. Open a single ZIP entry if the file is offline.
    with zipfile.ZipFile(path.parent.with_suffix(".zip")) as archive:
        matches = [s for s in archive.namelist() if Path(s).name == path.name]
        if len(matches) != 1:
            raise IOError(f"Cannot recover validation image {path.name}")
        return decode(io.BytesIO(archive.read(matches[0])))


@torch.inference_mode()
def predict(drive):
    torch.set_num_threads(2)
    path = drive / "Models/glint_cxr_partial_finetuning_best_thresold_0.28.pt"
    out = ROOT / "outputs/predictions/team_validation"
    out.mkdir(exist_ok=True, parents=True)
    meta = pd.read_csv(ROOT / "Data/splits/validation_metadata.csv")
    print("Reading GLINT validation checkpoint", flush=True)
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]):
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert ckpt["model_id"] == "Deepnoid/GLINT-CXR"
    cfg = DINOv3ViTConfig(hidden_size=1024, intermediate_size=4096, num_attention_heads=16,
                          num_hidden_layers=24, num_register_tokens=4, patch_size=16,
                          hidden_act="gelu", layer_norm_eps=1e-5, rope_theta=100.,
                          layerscale_value=1., key_bias=False, use_gated_mlp=False)
    cfg._attn_implementation = "sdpa"
    with torch.device("cuda"):
        model = nn.Module()
        model.encoder = nn.Module()
        model.encoder.vision_model = DINOv3ViTModel(cfg)
        model.classifier = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(.3), nn.Linear(1024,512),
                                         nn.GELU(), nn.Dropout(.3), nn.Linear(512,2))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    target = float(ckpt["val_metrics"]["auroc"])
    print("Expected validation AUROC",target,flush=True)
    del ckpt
    mean = torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]*255
    std = torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]*255
    scores = []
    partial = out / "glint.partial.csv"
    if partial.exists():
        stored = pd.read_csv(partial)
        assert stored.image_name.tolist() == meta.image_name.iloc[:len(stored)].tolist()
        assert stored.score.between(0,1).all()
        scores = stored.score.tolist()
        print("Recovered",len(scores),"predictions",flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pos in range(len(scores),len(meta),4):
            paths = [drive / "Training_Data/validation" / s for s in meta.image_name.iloc[pos:pos+4]]
            inp = torch.from_numpy(np.stack(list(pool.map(read,paths)))).cuda().permute(0,3,1,2)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                logits = model.classifier(model.encoder.vision_model(pixel_values=(inp-mean)/std).pooler_output)
            scores.extend(logits.float().softmax(1)[:,1].cpu().tolist())
            tmp = partial.with_suffix(".tmp")
            pd.DataFrame({"image_name":meta.image_name.iloc[:len(scores)],"score":scores}).to_csv(tmp,index=False)
            tmp.replace(partial)
            if pos % 200 == 0:
                print(len(scores), "images",flush=True)
    auc = roc_auc_score(meta.label, scores)
    print("Reproduced validation AUROC",auc,"AP",average_precision_score(meta.label,scores))
    if abs(auc-target) > 0.001:
        raise ValueError("Check encoder configuration against the saved run before comparison.")
    df = meta[["image_name","label"]].copy()
    df["prob_uncalibrated"] = scores
    df["optimal_threshold"] = 0.28  # supplied checkpoint name
    df.to_csv(out / "glint_validation.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive",type=Path,default=Path("G:/My Drive/NIH_ChestXray"))
    predict(parser.parse_args().drive)
