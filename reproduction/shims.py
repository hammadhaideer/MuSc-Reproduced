"""Helpers around the authors' unmodified MuSc code. None of them changes the method, a parameter or a metric definition.
  1. The OpenAI CLIP weights are read from pretrained_ckpts/clip (see scripts/fetch_checkpoints.sh) instead of ~/.cache/clip; the authors'
     loader still checks the SHA-256.
  2. fast_pro: the authors' cal_pro_score with every region extracted once and thresholds counted by binary search
     (tests/test_fast_pro.py: same values).
  3. GPU_MEM_GB=<n>: optional hard limit of the PyTorch memory of this process on shared GPUs.
"""
import os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CLIP_DIR = os.path.join(ROOT, "pretrained_ckpts", "clip")


def fast_pro(masks, amaps, max_step=200, expect_fpr=0.3):
    from skimage import measure
    from sklearn.metrics import auc
    lo, hi = amaps.min(), amaps.max()
    ths = np.arange(lo, hi, (hi - lo) / max_step)
    regions = [np.sort(m[r.coords[:, 0], r.coords[:, 1]]) for m, g in zip(amaps, masks) for r in measure.regionprops(measure.label(g))]
    normal = np.sort(amaps[masks == 0].ravel())
    above = lambda s: 1.0 - np.searchsorted(s, ths, side="right") / s.size
    pros, fprs = np.mean([above(s) for s in regions], axis=0), above(normal)
    keep = fprs < expect_fpr
    f = fprs[keep]
    return auc((f - f.min()) / (f.max() - f.min()), pros[keep])


def load_musc():
    """Import the authors' models/musc.py from the repository root and apply the helpers. Returns the module."""
    os.chdir(ROOT); sys.path[:0] = [ROOT, os.path.join(ROOT, "models", "backbone")]
    import torch
    if os.environ.get("GPU_MEM_GB") and torch.cuda.is_available():
        limit = float(os.environ["GPU_MEM_GB"]) * 2**30
        for i in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(min(1.0, limit / torch.cuda.get_device_properties(i).total_memory), i)
    import models.musc as M
    import utils.metrics
    utils.metrics.cal_pro_score = fast_pro
    create = M.open_clip.create_model_and_transforms

    def with_cache(*a, **k):
        k.setdefault("cache_dir", CLIP_DIR)
        return create(*a, **k)
    M.open_clip.create_model_and_transforms = with_cache
    return M
