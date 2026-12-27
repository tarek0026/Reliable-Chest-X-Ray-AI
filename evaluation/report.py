"""Rebuild the offline review from local validation predictions, without model training."""
import base64
import json
from pathlib import Path
import pandas as pd
from jinja2 import Environment, FileSystemLoader
from evaluation.validation_results import build, TABLES, FIGURES, ROOT, DENSE, RUN_DIR
from evaluation.validation_plots import render


def publish():
    table = build()
    primary = table[table.variable.eq("Overall") & table.seed.fillna(42).eq(42)]
    required = {"GLINT-CXR", "RBF SVM", "Logistic regression", "ResNet-50", DENSE}
    missing = required - set(primary.model)
    if missing:
        raise ValueError(f"Missing validation predictions for {sorted(missing)}. Keeping the published review.")
    if len(table) != 7 * 18 or set(table.loc[table.model.eq(DENSE), "seed"]) != {42, 123, 2026}:
        raise ValueError("The saved review requires all three DenseNet runs and full quality measurements.")
    glint = primary.loc[primary.model.eq("GLINT-CXR")].iloc[0]
    views = table[(table.model == DENSE) & (table.seed == 42) & (table.variable == "View")].set_index("group")
    sens_gap = 100 * (views.loc["AP", "sensitivity"] - views.loc["PA", "sensitivity"])
    spec_gap = 100 * (views.loc["PA", "specificity"] - views.loc["AP", "specificity"])
    render()
    docs = ROOT / "Documentations"
    tables = docs / "validation_tables"
    tables.mkdir(exist_ok=True)
    for name in ["all_groups.csv", "all_models.csv", "seed_summary.csv", "train_cutoffs.json"]:
        if (TABLES/name).is_file():
            (tables/name).write_bytes((TABLES/name).read_bytes())
    (tables/"history.csv").write_bytes((RUN_DIR/"history.csv").read_bytes())
    r = table[(table.model==DENSE) & (table.seed==42) & (table.variable=="Overall")].iloc[0]
    cards = [
        ("Validation AUROC",f"{r.auroc:.3f}",f"95% CI {r.auroc_low:.3f} – {r.auroc_high:.3f}"),
        ("Average precision",f"{r.auprc:.3f}","Abnormal share 50%"),
        ("F1 score",f"{r.f1:.3f}",f"Threshold {r.threshold:.3f}"),
        ("Sensitivity",f"{r.sensitivity:.1%}",f"Specificity {r.specificity:.1%}"),
    ]
    captions = {
        "01_learning":"The final fine-tuning epoch reached AUROC 0.7561, compared with 0.7516 after the two head-only epochs. This is a gain of 0.0045.",
        "02_curves":"A randomly chosen image with an abnormal label received a higher score than a normal one in about 76% of pairs, with half credit for ties.",
        "03_errors":"DenseNet identified 1,200 of 1,500 abnormal images. At this threshold it missed 300 abnormal labels and flagged 634 normal images.",
        "04_groups":f"AP sensitivity exceeded PA sensitivity by {sens_gap:.1f} percentage points. AP specificity was {spec_gap:.1f} points lower. The small 1–17 age group has a wide interval.",
        "05_quality":"Brightness is the mean grayscale value. Contrast is its standard deviation. Laplacian variance also depends on image content and processing.",
        "06_comparison":f"GLINT-CXR reached {glint.auroc:.3f} AUROC. The other four models scored close to 0.76. Small gaps alone do not establish a reliable ranking.",
        "07_heatmap":"Each model uses the same image groups. Age, view, sex and image quality can overlap, so these patterns cannot establish a cause.",
        "08_seeds":"DenseNet uses the same training and validation split in every run. Repeated training changes the initialization, dropout and order of examples."
    }
    figures={p.stem:base64.b64encode(p.read_bytes()).decode() for p in FIGURES.glob("*.png")}
    html=Environment(loader=FileSystemLoader(Path(__file__).parent),autoescape=True).get_template("review.html.j2")
    (docs/"Validation_Review.html").write_text(html.render(cards=cards, captions=captions, charts=figures,
                             rows=json.loads(table.to_json(orient="records"))), encoding="utf8")
    print("Saved", docs/"Validation_Review.html")


if __name__=="__main__":
    publish()
