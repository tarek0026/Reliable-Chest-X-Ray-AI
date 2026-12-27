"""Apply the locked subgroup protocol to complete per-model team prediction files."""
import argparse
import json
from pathlib import Path
import pandas as pd
from evaluation.validation_results import ROOT, report_rows, seed_stats
from evaluation.subgroup_analysis import QUALITY


def analyze(manifest, split, measurements, destination):
    # A manifest line identifies one trained model and its validation-selected threshold.
    runs = pd.read_csv(manifest)
    required = {"model", "seed", "path", "probability_column", "validation_threshold"}
    if not required.issubset(runs) or runs.empty or runs.duplicated(["model","seed"]).any():
        raise ValueError("Provide one complete manifest row per model and seed")
    if not runs.validation_threshold.between(0,1).all():
        raise ValueError("Invalid locked threshold")
    meta = pd.read_csv(ROOT / "Data/splits" / f"{split}_metadata.csv")
    quality = pd.read_csv(measurements)
    joined = meta.merge(quality[["image_name",*QUALITY]],on="image_name",validate="one_to_one")
    if len(joined) != len(meta) or joined[list(QUALITY)].isna().any().any():
        raise ValueError("Image-quality measurements must cover the selected split")
    cutoffs = json.loads((ROOT/"Documentations/validation_tables/train_cutoffs.json").read_text())
    rows = []
    for run in runs.itertuples(index=False):
        df = pd.read_csv(manifest.parent / run.path)
        if "split" in df and not df.split.eq(split).all():
            raise ValueError("Prediction split mismatch")
        if "optimal_threshold" in df and not df.optimal_threshold.sub(run.validation_threshold).abs().le(1e-6).all():
            raise ValueError("CSV threshold differs from the locked validation threshold")
        if run.probability_column not in df:
            raise ValueError(f"Missing {run.probability_column} for {run.model}")
        df["prob_uncalibrated"] = df[run.probability_column]
        df["optimal_threshold"] = run.validation_threshold
        run_seed = None if pd.isna(run.seed) else int(run.seed)
        rows.extend(report_rows(run.model,run_seed,df,joined,cutoffs,split))
    results = pd.DataFrame(rows)
    destination.mkdir(parents=True,exist_ok=True)
    results.to_csv(destination/f"{split}_subgroups.csv",index=False)
    seed_stats(results).to_csv(destination/f"{split}_seed_summary.csv")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("quality_csv",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--split",choices=["validation","test"],default="validation")
    args = parser.parse_args()
    result = analyze(args.manifest,args.split,args.quality_csv,args.destination)
    print(result.loc[result.variable.eq("Overall"),["model","seed","images","auroc","f1"]])
