"""Link the datasets into data/ as the authors' code expects them, and write VisA's meta.json from the official split_csv/1cls.csv.
Same content as the authors' datasets/visa_preprocess.py, which needs an older pandas and writes into the dataset folder.
usage (repository root): python reproduction/scripts/prepare_data.py --mvtec <MVTec AD root> --visa <VisA root>"""
import argparse, csv, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--mvtec"); ap.add_argument("--visa"); a = ap.parse_args()


def link(src, dst):
    src = os.path.abspath(src)
    if not os.path.isdir(src): raise SystemExit("missing " + src)
    if not os.path.lexists(dst): os.symlink(src, dst)


os.makedirs("data", exist_ok=True)
if a.mvtec:
    link(a.mvtec, "data/mvtec_anomaly_detection")
if a.visa:
    os.makedirs("data/visa", exist_ok=True); info = {"train": {}, "test": {}}; n = 0
    for r in csv.DictReader(open(os.path.join(a.visa, "split_csv", "1cls.csv"))):
        c, bad = r["object"], r["label"] == "anomaly"
        if c not in info["train"]:
            link(os.path.join(a.visa, c), "data/visa/" + c); info["train"][c], info["test"][c] = [], []
        info[r["split"]][c].append(dict(img_path=r["image"], mask_path=r["mask"] if bad else "", cls_name=c, specie_name="", anomaly=int(bad))); n += 1
    json.dump(info, open("data/visa/meta.json", "w"), indent=1)
    print("VisA images:", n, "test:", sum(len(v) for v in info["test"].values()))
