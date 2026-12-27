"""Continue the DenseNet notebook from a saved CPU handoff or the latest GPU batch."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("handoff", type=Path, help="Path to the original seed folder's cpu_handoff.pt")
args = parser.parse_args()
handoff = args.handoff.resolve(strict=True)
source_dir = handoff.parent
config = json.loads((source_dir / "config.json").read_text())
os.chdir(Path(__file__).resolve().parents[1])
nb = json.loads(Path("training_notebooks/04_DenseNet_Transfer_Learning.ipynb").read_text(encoding="utf8"))
cells = {cell["id"]: "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"}

# Reuse the project's data, model, threshold and evaluation code. Skip its fresh-run entry point.
for cell_id in ("config", "imports"):
    exec(compile(cells[cell_id], cell_id, "exec"))
if not torch.cuda.is_available():
    raise RuntimeError("Use .venv-gpu. CUDA is required for this transfer.")
torch.set_num_threads(2)
SEEDS = [config["seed"]]
RUN_TRAINING = True
BATCH_SIZE = config["batch_size"]
HEAD_EPOCHS, FINETUNE_EPOCHS = config["head_epochs"], config["finetune_epochs"]
HEAD_LR, BLOCK_LR = config["head_lr"], config["block_lr"]
DROPOUT, PATIENCE, WEIGHTS = config["dropout"], config["patience"], config["weights"]
run_root = OUTPUT_ROOT / "densenet" / (source_dir.parent.name + "_gpu")
run_dir = run_root / source_dir.name
run_dir.mkdir(parents=True, exist_ok=True)
latest = run_dir / "latest.pt"
if (run_dir / "finished.json").exists():
    raise SystemExit("This GPU run has already finished.")
for cell_id in ("resolve", "reader", "dataset", "model", "epoch"):
    body = cells[cell_id]
    exec(compile(body, cell_id, "exec"))
exec(compile(cells["export"].split("\nif RUN_TRAINING:")[0], "export", "exec"))


def progress(phase, current, batch, total):
    info = dict(phase=phase, stage=current["stage"], epoch=current["epoch"], batch=batch,
                batches=total, device=torch.cuda.get_device_name(0), pid=os.getpid(),
                timestamp=datetime.now().astimezone().isoformat(timespec="seconds"))
    save_path = run_dir / "progress.json"
    tmp = save_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(save_path)
    print(info, flush=True)


def save_state(current, model, optimizer):
    current.update(model=model.state_dict(), optimizer=optimizer.state_dict(),
                   cuda_rng=torch.cuda.get_rng_state(), rng=torch.get_rng_state())
    tmp = latest.with_suffix(".tmp")
    torch.save(current, tmp)
    tmp.replace(latest)


def train_seed(seed, output_root):
    checkpoint = latest if latest.is_file() else handoff
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["seed"] != seed or state["train_names"] != train_set.names or state["val_names"] != val_set.names:
        raise ValueError("The split or seed changed since the checkpoint.")
    print("Resuming", checkpoint, state["stage"], state["epoch"], "completed batches", state["done"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = BinaryDenseNet()
    model.load_state_dict(state["model"])
    model.to(DEVICE)
    optimizer = model.configure_stage(state["stage"] == "fine_tune")
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"])
    batch_rng = torch.Generator().set_state(state["next_rng"])
    gpu_config = dict(config, device="cuda", gpu=torch.cuda.get_device_name(0),
                      origin=str(handoff.relative_to(PROJECT)), cpu_versions=config["versions"],
                      versions={p: version(p) for p in config["versions"]})
    (run_dir / "config.json").write_text(json.dumps(gpu_config, indent=2))
    if not (run_dir / "best.pt").exists():
        shutil.copyfile(source_dir / "best.pt", run_dir / "best.pt")
    pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
    first_step = True
    while True:
        fine_tune = state["stage"] == "fine_tune"
        model.features.eval()
        model.head.train()
        if fine_tune:
            model.features.denseblock4.train()
            model.features.norm5.train()
        order = state["order"]
        if sorted(i for group in order for i in group) != list(range(len(train_set))):
            raise ValueError("Invalid batch indices")
        remaining = DataLoader(train_set, batch_sampler=order[state["done"]:], num_workers=0)
        for images, labels in remaining:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(DEVICE)), labels.to(DEVICE))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            state["loss_sum"] += loss.item() * len(labels)
            state["done"] += 1
            n = state["done"]
            if first_step or n % 100 == 0 or n == len(order):
                save_state(state, model, optimizer)
            if first_step or n % 10 == 0 or n == len(order):
                progress("train", state, n, len(order))
            first_step = False

        model.eval()
        val_sum, scores = 0.0, []
        with torch.no_grad():
            for i, (images, labels) in enumerate(val_loader, 1):
                logits = model(images.to(DEVICE))
                val_sum += loss_fn(logits, labels.to(DEVICE)).item() * len(labels)
                scores.append(logits.cpu())
                if i == 1 or i % 10 == 0 or i == len(val_loader):
                    progress("validation", state, i, len(val_loader))
        logits = torch.cat(scores)
        probs = logits.sigmoid().numpy()
        auc = float(roc_auc_score(val_df.label, probs))
        row = dict(stage=state["stage"], epoch=state["epoch"],
                   train_loss=state["loss_sum"] / len(train_set), val_loss=val_sum / len(val_set),
                   auroc=auc, auprc=float(average_precision_score(val_df.label, probs)))
        print("Epoch metrics", row, flush=True)
        state["history"].append(row)
        pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
        if auc > state["best_row"]["auroc"]:
            state.update(best_logits=logits, best_row=row, stale=0)
            tmp = run_dir / "best.tmp"
            torch.save(model.state_dict(), tmp)
            tmp.replace(run_dir / "best.pt")
        else:
            state["stale"] += 1
        limit = FINETUNE_EPOCHS if fine_tune else HEAD_EPOCHS
        if state["epoch"] >= limit or state["stale"] >= PATIENCE:
            if fine_tune:
                return state["best_logits"], state["best_row"], run_dir
            state.update(stage="fine_tune", epoch=1, stale=0)
            optimizer = model.configure_stage(True)
        else:
            state["epoch"] += 1
        loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=batch_rng)
        # Mirror DataLoader's draw for its worker seed before drawing the shuffled batches.
        torch.empty((), dtype=torch.int64).random_(generator=batch_rng)
        state.update(order=list(loader.batch_sampler), done=0, loss_sum=0.0,
                     next_rng=batch_rng.get_state())
        save_state(state, model, optimizer)


try:
    results = {seed: export_validation(seed, run_root) for seed in SEEDS}
    exec(compile(cells["validation-analysis"], "validation-analysis", "exec"))
    (run_dir / "finished.json").write_text(json.dumps(results, indent=2))
    print("Finished", results, flush=True)
finally:
    train_set.images.close()
    val_set.images.close()
