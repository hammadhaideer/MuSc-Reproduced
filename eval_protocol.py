"""Common evaluation entry point of the *-Reproduced repositories (MuSc, ICLR 2024).

Runs the official zero-shot method (frozen CLIP ViT-L/14@336px, no training, no prompts) on a folder of query images:
  out_dir/scores.csv        filename,image_score       (higher = more anomalous; the authors' score after RsCIN)
  out_dir/maps/<stem>.npy   float16 anomaly map        (img_size x img_size; higher = more anomalous)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, seed, versions, wall-clock time

MuSc is transductive: every query is scored against all other queries of the folder. Scores therefore depend on the whole folder, are only
comparable within one run, and need enough images (at least 5; the paper uses 42 to 200 per class). The images are read in file-name order; labels
and masks are never read. --ref_dir and --shots are accepted and ignored (zero-shot method).

example:
  python eval_protocol.py --ref_dir "" --query_dir Q --out_dir out --category screw --shots 0 --seed 0 --device cuda:0 --img_size 518
"""
import argparse, contextlib, csv, hashlib, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", default="", help="ignored (zero-shot)"); ap.add_argument("--query_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", required=True); ap.add_argument("--shots", type=int, default=0, help="ignored (zero-shot)")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--img_size", type=int, default=518)
a = ap.parse_args()
t0 = time.time()
query_dir, out_dir = os.path.abspath(a.query_dir), os.path.abspath(a.out_dir)
names = sorted(f for f in os.listdir(query_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")))
if len({os.path.splitext(n)[0] for n in names}) != len(names):
    sys.exit("two query images share the same file stem; map files would overwrite each other")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reproduction"))
import shims
M = shims.load_musc()
import numpy as np, torch, yaml
from PIL import Image
torch.manual_seed(a.seed); np.random.seed(a.seed)

# RsCIN window sizes are fixed per dataset in the authors' code: 8, 9 for VisA, 2, 3 for everything else
dataset = "visa" if a.category in M._CLASSNAMES_visa else "mvtec_ad"
need = max(5, 9 if dataset == "visa" else 3)
if len(names) < need:
    sys.exit(f"MuSc scores the queries against each other and needs at least {need} images for this category; found {len(names)}")
cfg = yaml.safe_load(open(os.path.join(shims.ROOT, "configs", "musc.yaml")))
cfg["datasets"].update(dataset_name=dataset, class_name=a.category, img_resize=a.img_size)
cfg["device"] = a.device.split(":")[1] if ":" in a.device else "0"
cfg["testing"].update(output_dir=os.path.join(out_dir, "_musc"), vis=False, save_excel=False)


class Queries(torch.utils.data.Dataset):
    def __init__(self, transform):
        self.t = transform

    def __len__(self):
        return len(names)

    def __getitem__(self, i):
        x = self.t(Image.open(os.path.join(query_dir, names[i])).convert("RGB"))
        return {"image": x, "mask": torch.zeros([1, *x.shape[1:]]), "is_anomaly": 0, "image_path": names[i]}  # placeholders, never used


result = {}


def keep(gt_sp, pr_sp, gt_px, pr_px):  # takes the place of the metric computation: there are no labels here
    result.update(scores=pr_sp, maps=pr_px)
    return [0.0] * 3, [0.0] * 4


M.compute_metrics = keep
M.MuSc.load_datasets = lambda self, category, divide_num=1, divide_iter=0: Queries(self.preprocess)
model = M.MuSc(cfg, seed=a.seed)
with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):  # the authors' code would print metrics, which do not exist without labels
    model.make_category_data(a.category)
if not np.isfinite(result["scores"]).all():
    sys.exit("non-finite scores: the query images are too few or identical")
os.makedirs(os.path.join(out_dir, "maps"), exist_ok=True)
for n, m in zip(names, result["maps"]):
    np.save(os.path.join(out_dir, "maps", os.path.splitext(n)[0] + ".npy"), m.squeeze().astype(np.float16))
with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows((n, float(s)) for n, s in zip(names, result["scores"]))
d = model.output_dir  # the authors' class creates empty output folders
while d != out_dir and not os.listdir(d):
    os.rmdir(d); d = os.path.dirname(d)
ck = os.path.join(shims.CLIP_DIR, "ViT-L-14-336px.pt")
json.dump({"method": "MuSc (ICLR 2024)", "official_repo": "https://github.com/xrli-U/MuSc", "official_commit": "b76b93da8bd3096a99964a96ae29d46f197a0651",
           "checkpoints": {os.path.basename(ck): hashlib.sha256(open(ck, "rb").read()).hexdigest()}, "category": a.category,
           "rscin_windows": [8, 9] if dataset == "visa" else [2, 3], "transductive": True, "img_size": a.img_size, "shots": 0, "seed": a.seed,
           "n_queries": len(names), "device": a.device, "torch": torch.__version__, "cuda": torch.version.cuda, "pixel_maps": True,
           "wall_clock_seconds": round(time.time() - t0, 1)}, open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(names)} scores and maps to {out_dir}")
