"""聚类：HDBSCAN(min_cluster_size=5, metric=cosine)，噪声点单列「零散失败」。

后端优先级：sklearn.cluster.HDBSCAN（>=1.3）→ hdbscan 第三方包 → 层次聚类兜底。
三条路径都不联网、无随机性（层次聚类用完全确定的平均连接）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

NOISE_LABEL = -1
NOISE_NAME = "零散失败"


@dataclass
class ClusterResult:
    labels: np.ndarray          # 每条样本的簇号，-1 为噪声
    backend: str
    min_cluster_size: int

    @property
    def clusters(self) -> list[int]:
        return sorted(int(c) for c in set(self.labels.tolist()) if c != NOISE_LABEL)

    def members(self, cluster_id: int) -> list[int]:
        return [i for i, c in enumerate(self.labels.tolist()) if c == cluster_id]

    def sizes(self) -> dict[int, int]:
        return {cid: len(self.members(cid)) for cid in self.clusters}

    def noise_indices(self) -> list[int]:
        return [i for i, c in enumerate(self.labels.tolist()) if c == NOISE_LABEL]


def _sklearn_hdbscan(vectors: np.ndarray, min_cluster_size: int) -> np.ndarray | None:
    try:
        from sklearn.cluster import HDBSCAN  # type: ignore
    except Exception:
        return None
    # 所有影响结果的参数都显式写死，不用默认值：
    #   min_samples = min_cluster_size（与需求的最小簇 5 对齐，避免版本默认值变更）
    #   cluster_selection_method = "eom"（默认值，显式写出以防将来改默认）
    #   allow_single_cluster = False（不允许把整批当成一个簇）
    #   copy = True（sklearn 1.10 起默认值会变）
    # HDBSCAN 本身不含随机初始化，给定向量即确定性输出；这一点由 test_stability 的重复跑断言验证。
    params = dict(
        min_cluster_size=min_cluster_size,
        min_samples=min_cluster_size,
        metric="cosine",
        cluster_selection_method="eom",
        allow_single_cluster=False,
        copy=True,
    )
    try:
        model = HDBSCAN(**params)
    except TypeError:  # 老版本没有 copy 参数
        params.pop("copy", None)
        model = HDBSCAN(**params)
    return model.fit_predict(vectors)


def _third_party_hdbscan(vectors: np.ndarray, min_cluster_size: int) -> np.ndarray | None:
    try:
        import hdbscan  # type: ignore
    except Exception:
        return None
    model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="cosine")
    return model.fit_predict(vectors)


def _agglomerative_fallback(vectors: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """兜底：余弦距离 0.35 阈值的平均连接。低于 min_cluster_size 的簇降级为噪声。"""
    from sklearn.cluster import AgglomerativeClustering

    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=0.35,
        metric="cosine",
        linkage="average",
    )
    raw = model.fit_predict(vectors)
    labels = np.full(len(vectors), NOISE_LABEL, dtype=int)
    next_id = 0
    for cid in sorted(set(int(c) for c in raw.tolist())):
        idx = [i for i, c in enumerate(raw.tolist()) if int(c) == cid]
        if len(idx) < min_cluster_size:
            continue
        for i in idx:
            labels[i] = next_id
        next_id += 1
    return labels


def cluster(vectors: np.ndarray, min_cluster_size: int = 5) -> ClusterResult:
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("vectors 必须是非空二维数组")

    labels = _sklearn_hdbscan(vectors, min_cluster_size)
    backend = "sklearn.HDBSCAN"
    if labels is None:
        labels = _third_party_hdbscan(vectors, min_cluster_size)
        backend = "hdbscan"
    if labels is None:
        labels = _agglomerative_fallback(vectors, min_cluster_size)
        backend = "AgglomerativeClustering(cosine, 0.35)"
    labels = np.asarray(labels, dtype=int)
    # HDBSCAN 的簇号不保证连续，重排成 0..k-1，便于报告与对齐
    uniq = sorted({int(c) for c in labels.tolist() if int(c) != NOISE_LABEL})
    remap = {old: new for new, old in enumerate(uniq)}
    labels = np.asarray([remap.get(int(c), NOISE_LABEL) for c in labels.tolist()], dtype=int)
    return ClusterResult(labels=labels, backend=backend, min_cluster_size=min_cluster_size)


def centers(vectors: np.ndarray, result: ClusterResult) -> dict[int, np.ndarray]:
    """簇中心 = 成员向量均值再归一化。噪声不产生中心。"""
    out: dict[int, np.ndarray] = {}
    for cid in result.clusters:
        idx = result.members(cid)
        if not idx:
            continue
        center = vectors[idx].mean(axis=0)
        norm = float(np.linalg.norm(center))
        out[cid] = center / norm if norm else center
    return out
