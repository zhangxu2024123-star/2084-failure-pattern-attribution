"""验收第 1 条：4 种人为构造失败模式、200 条虚构数据上的 ARI ≥ 0.7。

测试直接用交付的样例数据与 deterministic 后端跑完整链路，
打印 ARI、簇数、噪声数，便于人工核对。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from failures.cluster import cluster, centers
from failures.embed import DeterministicEmbedder
from failures.evaluate import adjusted_rand, cluster_stats
from failures.loader import describe_all, labels_of, load_cases

ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "data" / "dev_failures.jsonl"


@pytest.fixture(scope="module")
def run():
    cases = load_cases(DEV)
    assert len(cases) == 200, "样例数据应为 200 条"
    embedder = DeterministicEmbedder().fit(describe_all(cases))
    vectors = embedder.encode(describe_all(cases))
    result = cluster(vectors, min_cluster_size=5)
    return cases, result, vectors


def test_dataset_shape(run):
    cases, _, _ = run
    labels = labels_of(cases)
    assert len(set(labels)) == 4, "应为 4 种人为构造的失败模式"
    for name in set(labels):
        assert labels.count(name) == 50, "每种模式 50 条"


def test_ari_above_threshold(run):
    cases, result, _ = run
    ari = adjusted_rand(labels_of(cases), result.labels)
    stats = cluster_stats(result.labels)
    print("\nadjusted_rand_score = %.4f (labels=4, clusters=%d, noise=%d) backend=%s"
          % (ari, stats["clusters"], stats["noise"], result.backend))
    print("ARI >= 0.70 -> %s" % ("PASS" if ari >= 0.70 else "FAIL"))
    assert ari >= 0.70


def test_cluster_count_close_to_four(run):
    cases, result, _ = run
    assert 4 <= len(result.clusters) <= 8, (
        "聚类数应与 4 种模式接近；少量拆分来自 15%% 用例使用了另一种措辞，属预期"
    )


def test_noise_share_bounded(run):
    cases, result, _ = run
    noise = len(result.noise_indices())
    assert noise / len(cases) <= 0.2, "噪声占比应 ≤20%%，实际 %.1f%%" % (100 * noise / len(cases))


def test_centers_are_normalised(run):
    _, result, vectors = run
    for cid, center in centers(vectors, result).items():
        assert abs(float(np.linalg.norm(center)) - 1.0) < 1e-9
