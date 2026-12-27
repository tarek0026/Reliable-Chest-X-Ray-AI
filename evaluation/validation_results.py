"""Join validation predictions by image ID. Summarize full cohorts and subgroups."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from evaluation.subgroup_analysis import prepare_groups, quality_cutoffs, QUALITY

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CACHE = OUT / "densenet/frozen_chex224"
RUN = "20261227T044116858552Z_gpu"
RUN_DIR = OUT / "densenet" / RUN / "seed_42"
TABLES = OUT / "statistical_reporting" / RUN / "validation_review"
FIGURES = ROOT / "Documentations/figures/densenet"
DENSE = "DenseNet-121"
GROUPS = {"view_position":"View", "age_group":"Age", "patient_sex":"Sex",
          "brightness_mean_group":"Brightness", "contrast_std_group":"Contrast",
          "laplacian_variance_group":"Sharpness"}
BASE = OUT / "predictions"
TEAM = BASE / "team_validation"


def inputs():
    for name, fname in [("Logistic regression","logistic"), ("RBF SVM","svm"),
                        ("ResNet-50","resnet512"), ("GLINT-CXR","glint")]:
        path = TEAM / f"{fname}_validation.csv"
        if path.exists():
            yield name, None if name == "ResNet-50" else 42, path
    for seed in [42, 123, 2026]:
        folder = RUN if seed == 42 else "repeated_chex224"
        path = BASE / folder / f"densenet121_seed_{seed}_validation_predictions.csv"
        if seed == 42 or path.is_file():
            yield DENSE, seed, path


def metadata():
    train, val = [pd.read_csv(ROOT / f"Data/splits/{s}_metadata.csv") for s in ("train","validation")]
    assert not set(train.patient_id).intersection(val.patient_id)
    assert train.image_name.is_unique and val.image_name.is_unique
    if all((CACHE / f"{s}.csv").is_file() for s in ("train","validation")):
        train_q, val_q = [pd.read_csv(CACHE / f"{s}.csv") for s in ("train","validation")]
        if len(train_q) == len(train) and len(val_q) == len(val):
            for q, split in [(train_q,train), (val_q,val)]:
                assert q.image_name.tolist() == split.image_name.tolist()
                assert np.isfinite(q[list(QUALITY)].to_numpy()).all()
            cuts = quality_cutoffs(train_q)
            (TABLES / "train_cutoffs.json").write_text(json.dumps(cuts,indent=2))
            return val.merge(val_q,on="image_name",validate="one_to_one"), cuts
    return val, {}


def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=np.asarray(b)!=0)


def bootstrap(y,p,positive,ids,repeats=2000):
    """Weighted Mann-Whitney AUROC with half credit for ties, resampling patients."""
    rng = np.random.default_rng(42)
    patients, inv = np.unique(ids,return_inverse=True)
    n = len(patients)
    sort = np.argsort(-p,kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(p[sort]))+1]
    truth, flag = y[sort], positive[sort]
    samples = []
    for k in range(0,repeats,64):
        size = min(64,repeats-k)
        draws = rng.integers(n,size=(size,n)) + n*np.arange(size)[:,None]
        w = np.bincount(draws.ravel(),minlength=n*size).reshape(size,n)[:,inv[sort]]
        pos = np.add.reduceat(w*truth,edges,axis=1)
        neg = np.add.reduceat(w*(1-truth),edges,axis=1)
        a, b = pos.cumsum(axis=1), neg.cumsum(axis=1)
        total_p, total_n = a[:,-1], b[:,-1]
        auc = divide(((a-.5*pos)*neg).sum(axis=1),total_p*total_n)
        ap = divide((np.nan_to_num(divide(a,a+b))*pos).sum(axis=1),total_p)
        tp = (w*(truth & flag)).sum(axis=1)
        tn = (w*((1-truth) & (1-flag))).sum(axis=1)
        samples.append(np.column_stack([auc,ap,divide(tp,total_p),divide(tn,total_n),
                         divide(2*tp,total_p+tp+total_n-tn),divide(tp+tn,total_p+total_n)]))
    return np.vstack(samples)


def evaluate(group):
    y = group.label.to_numpy(dtype=int)
    p = group.prob_uncalibrated.to_numpy(dtype=float)
    flag = group.prediction.to_numpy(dtype=int)
    tn,fp,fn,tp = confusion_matrix(y,flag,labels=[0,1]).ravel()
    bins = np.minimum((p*15).astype(int),14)
    ece = np.abs(np.bincount(bins, weights=y-p)).sum()/len(y)
    values = dict(images=len(y), patients=group.patient_id.nunique(), positives=tp+fn, negatives=tn+fp,
                  tn=tn,fp=fp,fn=fn,tp=tp,threshold=group.optimal_threshold.iloc[0],
                  auroc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,
                  auprc=average_precision_score(y,p) if y.sum() else np.nan,
                  precision=tp/(tp+fp) if tp+fp else np.nan,
                  sensitivity=tp/(tp+fn) if tp+fn else np.nan,
                  specificity=tn/(tn+fp) if tn+fp else np.nan,
                  f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else np.nan,accuracy=(tp+tn)/len(y),
                  brier=np.mean((y-p)**2),ece_15=ece)
    for rate in (10,20,30):
        values[f"referral_{rate}"] = group[f"refer_{rate}"].mean()
    sample = bootstrap(y,p,flag,group.patient_id.to_numpy())
    values["valid_draws"] = np.isfinite(sample[:,0]).sum()
    for j,name in enumerate(["auroc","auprc","sensitivity","specificity","f1","accuracy"]):
        valid = sample[np.isfinite(sample[:,j]),j]
        if len(valid):
            values[name+"_low"],values[name+"_high"] = np.percentile(valid,[2.5,97.5])
    return values


def report_rows(model, seed, df, meta, cuts, split="validation"):
    if "split" in df and not df.split.eq(split).all():
        raise ValueError(f"Expected {split} predictions")
    if "seed" in df and seed is not None and not df.seed.eq(seed).all():
        raise ValueError("Seed mismatch")
    merged = prepare_groups(df,meta,cuts)
    # Binary entropy has the same order as proximity to 0.5. Rank the entire
    # cohort once so subgroup referral rates can differ. Break ties by filename.
    rank = np.lexsort((merged.image_name.to_numpy(), abs(merged.prob_uncalibrated.to_numpy()-.5)))
    for rate in (10,20,30):
        referred = np.zeros(len(merged),dtype=bool)
        referred[rank[:round(len(merged)*rate/100)]] = True
        merged[f"refer_{rate}"] = referred
    # Round-tripping a probability through CSV must not change the chosen class.
    if "pred_at_optimal_threshold" in df:
        exported = df.set_index("image_name").loc[merged.image_name,"pred_at_optimal_threshold"].to_numpy()
        if not np.isin(exported,[0,1]).all():
            raise ValueError("Predicted classes must be binary")
        if not np.array_equal(exported,merged.prediction):
            diff = merged[exported!=merged.prediction]
            if not np.allclose(diff.prob_uncalibrated,diff.optimal_threshold,atol=1e-7,rtol=0):
                raise ValueError("Class and threshold disagree")
            merged["prediction"] = exported
    rows = [dict(model=model,seed=seed,variable="Overall",group="All",**evaluate(merged))]
    for column,label in GROUPS.items():
        if column not in merged:
            continue
        for name,sub in merged.groupby(column,observed=True,dropna=False):
            rows.append(dict(model=model,seed=seed,variable=label,group=name,**evaluate(sub)))
    return rows


def seed_stats(table):
    rep = table.groupby(["model","variable","group"])[
        ["auroc","auprc","sensitivity","specificity","f1","accuracy"]].agg(["count","mean","std"])
    rep.columns = ["_".join(col) for col in rep.columns]
    return rep


def build():
    TABLES.mkdir(exist_ok=True,parents=True)
    meta,cuts = metadata()
    rows = []
    for model,seed,path in inputs():
        df = pd.read_csv(path)
        rows.extend(report_rows(model,seed,df,meta,cuts))
        print(model,seed,"checked",len(df),"predictions",flush=True)
    table = pd.DataFrame(rows)
    table["seed"] = table.seed.astype("Int64")
    overall = table[table.variable.eq("Overall")].copy()
    table.to_csv(TABLES / "all_groups.csv",index=False)
    overall.to_csv(TABLES / "all_models.csv",index=False)
    seed_stats(table).to_csv(TABLES / "seed_summary.csv")
    return table


if __name__ == "__main__":
    build()
