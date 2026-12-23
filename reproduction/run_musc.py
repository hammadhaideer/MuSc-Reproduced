"""Run the authors' unmodified examples/musc_main.py with the helpers of shims.py, and save what it computes:
  <out>/scores/<class>.csv   image,label,image_score    (after RsCIN, the authors' final image score)
  <out>/metrics.json         the seven metrics per class in %, unrounded
usage (repository root): python reproduction/run_musc.py --out reproduction/results/mvtec -- <arguments of examples/musc_main.py>"""
import csv, json, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shims

i = sys.argv.index("--"); out = os.path.abspath(sys.argv[sys.argv.index("--out") + 1])
sys.argv = ["musc_main.py"] + sys.argv[i + 1:]
M = shims.load_musc()
os.makedirs(os.path.join(out, "scores"), exist_ok=True)
state, metrics = {}, {}
load, compute = M.MuSc.load_datasets, M.compute_metrics


def load_datasets(self, category, divide_num=1, divide_iter=0):
    d = load(self, category, divide_num=divide_num, divide_iter=divide_iter)
    if divide_iter == 0:
        state.update(category=category, paths=[])
    state["paths"] += [x[2] for x in d.data_to_iterate]
    return d


def compute_metrics(gt_sp, pr_sp, gt_px, pr_px):
    im, px = compute(gt_sp, pr_sp, gt_px, pr_px)
    c = state["category"]; assert len(state["paths"]) == len(pr_sp)
    with open(os.path.join(out, "scores", c + ".csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["image", "label", "image_score"])
        w.writerows((p, int(g), repr(float(s))) for p, g, s in zip(state["paths"], gt_sp, pr_sp))
    names = ("I-AUROC", "I-F1max", "I-AP", "P-AUROC", "P-F1max", "P-AP", "PRO")
    metrics[c] = {n: 100 * float(v) for n, v in zip(names, [*im, *px])}
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    return im, px


M.MuSc.load_datasets, M.compute_metrics = load_datasets, compute_metrics
runpy.run_path(os.path.join(shims.ROOT, "examples", "musc_main.py"), run_name="__main__")
