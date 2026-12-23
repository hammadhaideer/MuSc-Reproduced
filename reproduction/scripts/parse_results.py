"""results/<dataset>/metrics.json (written by run_musc.py) -> tables/summary.csv and tables/per_class.csv. A dataset is listed only when all its classes
are finished; image AUROC is recomputed from the saved per-image scores and must agree."""
import csv, json, os
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
paper = json.load(open(os.path.join(ROOT, "paper_values.json"))); names = paper["metrics"]; rows, per = [], []
for ds, n in (("mvtec", 15), ("visa", 12)):
    p = os.path.join(ROOT, "results", ds, "metrics.json")
    m = json.load(open(p)) if os.path.exists(p) else {}
    if len(m) != n:
        print(f"{ds}: {len(m)} of {n} classes finished"); continue
    for c, v in m.items():
        r = list(csv.DictReader(open(os.path.join(ROOT, "results", ds, "scores", c + ".csv"))))
        au = 100 * roc_auc_score([int(x["label"]) for x in r], [float(x["image_score"]) for x in r])
        assert abs(au - v["I-AUROC"]) < 1e-6, (c, au, v["I-AUROC"])
        per.append(dict(dataset=ds, category=c, **{k: f"{v[k]:.2f}" for k in names}))
    for i, k in enumerate(names):
        x = sum(v[k] for v in m.values()) / n
        rows.append(dict(dataset=ds, shots=0, metric=k, paper=paper[ds][i], official_readme=f"{paper[ds + '_readme'][i]:.2f}", mine=f"{x:.2f}", diff=f"{x - paper[ds][i]:+.2f}"))
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
for f, t in (("summary.csv", rows), ("per_class.csv", per)):
    if t:
        with open(os.path.join(ROOT, "tables", f), "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(t[0]), lineterminator="\n"); w.writeheader(); w.writerows(t)
for r in rows:
    print("| {dataset} | {metric} | {shots} | {paper} | {official_readme} | {mine} | {diff} |".format(**r))
