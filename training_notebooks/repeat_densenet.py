"""Repeat the notebook's two-stage training with cached, permanently frozen features."""
from pathlib import Path
import json
import os

os.chdir(Path(__file__).resolve().parents[1])
notebook = Path("training_notebooks/04_DenseNet_Transfer_Learning.ipynb")
code = {c["id"]: "".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf8"))["cells"]}
# The named definitions and selection rules come from the training notebook.
for section in ("config","imports","resolve","model","epoch","fit","export"):
    body = code[section].split("\nif RUN_TRAINING:")[0]
    exec(compile(body,section,"exec"))
assert DEVICE.type == "cuda"
torch.set_num_threads(2)
cache = OUTPUT_ROOT / "densenet/frozen_chex224"
SEEDS = [123, 2026]


class CachedPrefix(Dataset):
    def __init__(self, split, meta):
        assert pd.read_csv(cache / f"{split}.csv").image_name.tolist() == meta.image_name.tolist()
        self.arr = np.load(cache / f"{split}.npy", mmap_mode="r")
        self.labels = meta.label.to_numpy(dtype=np.float32)
        assert self.arr.shape == (len(meta),512,7,7)

    def __getitem__(self,index):
        return torch.tensor(self.arr[index]),self.labels[index]

    def __len__(self):
        return len(self.labels)


OriginalNet = BinaryDenseNet


class BinaryDenseNet(OriginalNet):
    def forward(self, x):
        # The first three dense blocks never change in either stage.
        # Keep them registered so best.pt can still run from raw pixels.
        return self.head(self.features.norm5(self.features.denseblock4(x))).squeeze(1)


train_set = CachedPrefix("train",train_df)
val_set = CachedPrefix("validation",val_df)
val_loader = DataLoader(val_set,batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
run_root = OUTPUT_ROOT / "densenet" / "repeated_chex224"
for seed in SEEDS:
    done = OUTPUT_ROOT / "predictions" / run_root.name / f"densenet121_seed_{seed}_validation_predictions.csv"
    if not done.is_file():
        print("Seed", seed, flush=True)
        print(export_validation(seed,run_root), flush=True)
    else:
        print("Existing predictions",done)
