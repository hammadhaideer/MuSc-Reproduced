# MuSc-Reproduced: MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images

**Reproduction** of the paper [MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images](https://proceedings.iclr.cc/paper_files/paper/2024/hash/096b1019463f34eb241e87cfce8dfe16-Abstract-Conference.html) (ICLR 2024). This is **not** the official implementation. It is a fork of the authors' code ([xrli-U/MuSc](https://github.com/xrli-U/MuSc), MIT licence, commit `b76b93da8bd3096a99964a96ae29d46f197a0651`) plus a reproduction layer, released under the same licence. The authors' code files are unchanged; their README is kept as [README_original.md](README_original.md).

## Introduction
MuSc detects anomalies without training, prompts or normal reference images. It uses the unlabeled test images themselves: patch features of a frozen CLIP ViT-L/14@336px are aggregated over neighbourhoods of three sizes (LNAMD), every patch is scored by its distance to the most similar patches in the other test images (MSM), and image scores are smoothed over similar images (RsCIN).

![](assets/pipeline.png)

In this reproduction the zero-shot results of the paper's Table 1 are re-run on MVTec AD and VisA. Status: **in progress** - results are added when the runs finish; no number is shown until it comes from a run.

## Running MuSc (reproduced)

### Environment Installation
```
git clone https://github.com/hammadhaideer/MuSc-Reproduced.git
cd MuSc-Reproduced
pip install -r reproduction/requirements.txt
```

### Prepare pretrained checkpoints
```
bash reproduction/scripts/fetch_checkpoints.sh
```
downloads the public OpenAI CLIP ViT-L/14@336px weights and checks their SHA-256 ([list](reproduction/provenance/checkpoints.sha256)). MuSc has no weights of its own.

### Prepare data
#### MVTec AD
Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).
#### VisA
Download [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) with the official `split_csv/1cls.csv`. Then
```
python reproduction/scripts/prepare_data.py --mvtec /path/MVTec-AD --visa /path/VisA
```
links both datasets into `data/` and writes the `meta.json` of VisA.

### Run the test script
```
GPU=0 bash test.sh
```
runs the authors' `examples/musc_main.py` on both datasets and builds the table (`SMOKE=1` = one class per dataset, `DATASETS=visa` = one dataset). On a shared GPU, `GPU_MEM_GB=12` sets a hard memory limit for the process.

## Common evaluation interface
`eval_protocol.py` scores any folder of query images:
```
python eval_protocol.py --ref_dir "" --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 0 --seed 0 --device cuda:0 --img_size 518
```
- MuSc is zero-shot: `--ref_dir` and `--shots` are accepted and ignored.
- **MuSc is transductive.** Every query is scored against all other queries in the folder, so scores depend on the whole folder and are comparable only within one run. At least 5 images are needed (9 for VisA class names); the paper uses 42 to 200 per class.
- `--category` selects the image-level smoothing windows that the authors fix per dataset: 8 and 9 for VisA class names, 2 and 3 for any other name.
- Labels and masks are never read.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, 518x518, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python reproduction/tests/smoke_test.py --mvtec <MVTec AD root>` (1 category, 10 queries, finite scores, anomalous > normal on average, same seed twice gives identical scores), log in [logs/smoke_test.log](logs/smoke_test.log).

## Citation:
If you found MuSc useful, please cite the original paper (this repository only reproduces it):
```
@inproceedings{li2024musc,
  title={MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images},
  author={Li, Xurui and Huang, Ziming and Xue, Feng and Zhou, Yu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
}
```

## Acknowledgement
All credit for the method and code goes to the authors of MuSc ([xrli-U/MuSc](https://github.com/xrli-U/MuSc)).
