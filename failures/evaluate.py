"""评测：聚类质量与逐条验收证据（交付物第 6 项）。

ARI 计算把噪声簇（-1）当成一个独立簇，与需求里「噪声点单列零散失败」一致。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def adjusted_rand(labels_true: Sequence[str], labels_pred: Sequence[int]) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(list(labels_true), list(labels_pred)))


def cluster_stats(labels_pred: Sequence[int]) -> dict[str, int]:
    values = list(labels_pred)
    clusters = sorted({v for v in values if v != -1})
    noise = sum(1 for v in values if v == -1)
    return {"n": len(values), "clusters": len(clusters), "noise": noise}
