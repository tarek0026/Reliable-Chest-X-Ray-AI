"""Measure quality on train/validation and reuse frozen DenseNet features for later seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchxrayvision as xrv

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/densenet/frozen_chex224"
WEIGHTS = "densenet121-res224-chex"
BATCH = 16
cv2.setNumThreads(1)
torch.set_num_threads(2)


def measure(path):
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"))
    brightness, contrast = cv2.meanStdDev(gray)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = cv2.meanStdDev(lap)[1].item() ** 2
    del lap
    x = xrv.datasets.normalize(gray.astype(np.float32), 255)[None, :, :]
    x = xrv.datasets.XRayCenterCrop()(x)
    x = xrv.datasets.XRayResizer(224)(x)
    return x, [path.name, brightness.item(), contrast.item(), sharpness]


@torch.no_grad()
def prepare(images, workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    net = xrv.models.DenseNet(weights=WEIGHTS).eval().cuda()
    prefix = net.features[:-2]
    assert list(net.features._modules)[-2:] == ['denseblock4', 'norm5']
    start = time.monotonic()
    # Keep only a bounded number of image tensors in memory.
    for split in ("validation", "train"):
        df = pd.read_csv(ROOT / f"Data/splits/{split}_metadata.csv")
        assert df.image_name.is_unique and df.split.eq(split).all()
        stem = CACHE / split
        data_file = stem.with_suffix(".npy")
        metrics = stem.with_suffix(".csv")
        cols = ["image_name", "brightness_mean", "contrast_std", "laplacian_variance"]
        resume = data_file.exists() and metrics.exists()
        rows = pd.read_csv(metrics) if resume else pd.DataFrame(columns=cols)
        if rows.image_name.tolist() != df.image_name.iloc[:len(rows)].tolist():
            raise ValueError("Cached split order changed")
        data = np.lib.format.open_memmap(data_file, mode="r+" if resume else "w+",
                                        dtype="float32", shape=(len(df),512,7,7))
        offset = len(rows)
        pending = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for first in range(offset, len(df), BATCH):
                names = df.image_name.iloc[first:first+BATCH]
                images_np, quality = zip(*pool.map(measure, [images / split / s for s in names]))
                x = torch.from_numpy(np.stack(images_np)).cuda()
                features = prefix(x)
                if first == 0:
                    torch.testing.assert_close(net.features[-2:](features), net.features(x))
                data[first:first+len(names)] = features.cpu().numpy()
                pending.extend(quality)
                done = first + len(names)
                if len(pending) >= 256 or done == len(df):
                    data.flush()
                    pd.DataFrame(pending, columns=cols).to_csv(
                        metrics, mode="a" if offset else "w", index=False, header=not offset)
                    offset = done
                    pending.clear()
                    print(split, done, "/", len(df), "elapsed", round(time.monotonic()-start), flush=True)
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("G:/My Drive/NIH_ChestXray/Training_Data"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare(args.images, args.workers)
