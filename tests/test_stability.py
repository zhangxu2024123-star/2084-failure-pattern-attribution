"""验收第 1 条的稳健性：换 SVD 随机种子、换最小簇大小，ARI 仍须 ≥ 0.7。

只有单次跑出高分，可能是种子或参数据碰巧合适；这里用 3 个种子 × 2 个参数各跑一遍，
把每次的 ARI、簇数、噪声贴出来，任何一个低于 0.7 就失败。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from failures.cluster import cluster
from failures.embed import DeterministicEmbedder
from failures.evaluate import adjusted_rand, cluster_stats
from failures.loader import describe_all, labels_of, load_cases

ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "data" / "dev_failures.jsonl"

SEEDS = (42, 7, 123)
SIZES = (5, 8)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("min_size", SIZES)
def test_ari_stable_across_seeds_and_sizes(seed, min_size):
    cases = load_cases(DEV)
    texts = describe_all(cases)
    vectors = DeterministicEmbedder(random_state=seed).fit(texts).encode(texts)
    result = cluster(vectors, min_cluster_size=min_size)
    ari = adjusted_rand(labels_of(cases), result.labels)
    stats = cluster_stats(result.labels)
    print("\nseed=%d min_cluster_size=%d -> ARI %.4f (clusters=%d, noise=%d)"
          % (seed, min_size, ari, stats["clusters"], stats["noise"]))
    assert ari >= 0.70


def test_pattern_to_cluster_mapping_is_pure():
    """7 个簇来自「同一模式被拆成两簇」，不是「不同模式被混在一簇」。

    断言：每个簇内的真实标签纯度 = 1.0（没有跨模式混簇）。
    """
    cases = load_cases(DEV)
    texts = describe_all(cases)
    vectors = DeterministicEmbedder().fit(texts).encode(texts)
    result = cluster(vectors, min_cluster_size=5)

    pure, mixed = 0, []
    for cid in result.clusters:
        labels = {cases[i].label for i in result.members(cid)}
        if len(labels) == 1:
            pure += 1
        else:
            mixed.append((cid, sorted(labels)))
    noise_labels = {cases[i].label for i in result.noise_indices()}
    print("\n簇纯度：%d/%d 个簇只含单一模式；噪声 %d 条，标签集合 %s"
          % (pure, len(result.clusters), len(result.noise_indices()), sorted(noise_labels)))
    assert not mixed, "出现跨模式混簇：%s" % mixed


def test_cosine_metric_matches_euclidean_on_normalised_vectors():
    """向量已 L2 归一化时，余弦与欧氏距离的邻域关系一致：两种 metric 应给出同样的簇划分。"""
    import numpy as np
    from sklearn.cluster import HDBSCAN

    cases = load_cases(DEV)
    texts = describe_all(cases)
    vectors = DeterministicEmbedder().fit(texts).encode(texts)
    assert abs(float(np.linalg.norm(vectors[0])) - 1.0) < 1e-9, "向量必须已归一化"

    cosine_labels = HDBSCAN(min_cluster_size=5, metric="cosine", copy=True).fit_predict(vectors)
    euclid_labels = HDBSCAN(min_cluster_size=5, metric="euclidean", copy=True).fit_predict(vectors)
    same = (cosine_labels == euclid_labels).mean()
    print("\ncosine 与 euclidean 两种 metric 的标签一致率：%.1f%%" % (100 * same))
    assert same == 1.0, "归一化后的余弦与欧氏应得到完全相同的划分"


def test_clustering_is_deterministic():
    """同一份向量重复跑 3 次，标签逐元素相同：HDBSCAN 无随机初始化，参数全部显式写死。"""
    import numpy as np

    cases = load_cases(DEV)
    texts = describe_all(cases)
    vectors = DeterministicEmbedder().fit(texts).encode(texts)
    runs = [cluster(vectors, min_cluster_size=5).labels for _ in range(3)]
    for other in runs[1:]:
        assert np.array_equal(runs[0], other)
    print("\n重复跑 3 次，标签完全一致（%d 条样本，%d 个簇）"
          % (len(runs[0]), len({int(x) for x in runs[0] if x != -1})))
