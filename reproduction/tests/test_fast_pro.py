"""fast_pro must equal the authors' cal_pro_score.   usage (repository root): python reproduction/tests/test_fast_pro.py"""
import os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", ".."), os.path.join(here, "..")]
from utils.metrics import cal_pro_score
from shims import fast_pro
rng = np.random.default_rng(0)
for trial in range(3):
    n, h = 12, 96
    masks = np.zeros((n, h, h), dtype=np.int32)
    for i in range(n):
        for _ in range(rng.integers(0, 3)):
            y, x = rng.integers(10, h - 10, 2); r = int(rng.integers(3, 9))
            yy, xx = np.ogrid[:h, :h]; masks[i][(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = 1
    amaps = rng.random((n, h, h)) + masks * 0.35
    a, b = cal_pro_score(masks, amaps.copy()), fast_pro(masks, amaps.copy())
    print(trial, a, b, abs(a - b)); assert abs(a - b) < 1e-9
print("PASSED: fast_pro == cal_pro_score")
