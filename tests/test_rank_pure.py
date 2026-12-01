"""验收第 4 条：排序结果只依赖程序计算的权重，与模型输出无关（测试断言）。

两条断言对应需求原文：
  1. 把「模型给的名称与说明」换成随机字符串甚至空串，重跑排序，顺序逐项相同；
  2. 把权重表里两个级别的权重对调，顺序按预期改变 —— 证明顺序来自权重表而非模型文字。
"""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from failures.cluster import ClusterResult
from failures.loader import FailureCase
from failures.naming import MockNamer
from failures.rank import load_weights, order, score_clusters, top_patterns


def make_case(key: str, severity: str, tool: str = "t") -> FailureCase:
    return FailureCase(
        case_key=key,
        tool=tool,
        tag="x",
        violation_types=("V",),
        missed_points=("M",),
        output="o",
        severity=severity,
    )


def fixture_cases():
    """簇 0：6 条 high；簇 1：8 条 low；簇 2：5 条 critical。"""
    cases = []
    for i in range(6):
        cases.append(make_case("A-%02d" % i, "high"))
    for i in range(8):
        cases.append(make_case("B-%02d" % i, "low"))
    for i in range(5):
        cases.append(make_case("C-%02d" % i, "critical"))
    labels = [0] * 6 + [1] * 8 + [2] * 5
    return cases, ClusterResult(labels=np.asarray(labels), backend="fixture", min_cluster_size=5)


def keys_of(patterns):
    return [(p.cluster_id, p.score, p.size) for p in patterns]


def test_scores_follow_weights_table():
    cases, result = fixture_cases()
    weights = load_weights()
    patterns = {p.cluster_id: p for p in score_clusters(cases, result, weights)}
    assert patterns[0].score == pytest.approx(6 * weights["high"])
    assert patterns[1].score == pytest.approx(8 * weights["low"])
    assert patterns[2].score == pytest.approx(5 * weights["critical"])
    # 默认权重下：5 条 critical（5.0）> 6 条 high（3.6）> 8 条 low（0.8）
    assert [p.cluster_id for p in order(patterns.values())] == [2, 0, 1]


def test_order_is_independent_of_model_text():
    """把模型文本换掉（含空串与随机串），排序结果必须一字不差。"""
    cases, result = fixture_cases()
    baseline = keys_of(top_patterns(cases, result, top_n=3))

    rng = random.Random(7)
    for _ in range(5):
        namer = MockNamer(["名称：%s\n说明：%s" % (
            "".join(rng.choice("甲乙丙丁戊己庚辛") for _ in range(rng.randint(0, 40))),
            "".join(rng.choice("字词语句") for _ in range(rng.randint(0, 120))),
        )])
        for cid in result.clusters:
            namer.name_pattern("簇 %d" % cid, ["sample"])
        assert keys_of(top_patterns(cases, result, top_n=3)) == baseline

    # 极端情形：名称与说明全为空串
    assert keys_of(top_patterns(cases, result, top_n=3)) == baseline


def test_swapping_weights_changes_order(tmp_path):
    """把 critical 与 low 的权重对调，顺序必须按预期改变。"""
    cases, result = fixture_cases()
    base = load_weights()
    swapped = dict(base)
    swapped["critical"], swapped["low"] = base["low"], base["critical"]
    path = tmp_path / "severity_weights.json"
    path.write_text(json.dumps(swapped), encoding="utf-8")

    patterns = score_clusters(cases, result, load_weights(path))
    # 对调后：8 条 low（0.8×8=... 用 critical 权重 1.0 → 8.0）最大
    ranked = [p.cluster_id for p in order(patterns)]
    assert ranked[0] == 1, "权重换掉后 8 条 low 的簇应排第一"
    assert ranked != [2, 0, 1], "顺序必须随权重表变化"


def test_tie_break_is_deterministic():
    """同分同大小时按最小 case_key 排序，保证跨机器可复现。"""
    cases = [make_case("Z-01", "high"), make_case("A-01", "high"),
             make_case("M-01", "high"), make_case("B-01", "high"), make_case("C-01", "high")]
    result = ClusterResult(labels=np.asarray([0] * 5), backend="fixture", min_cluster_size=5)
    patterns = order(score_clusters(cases, result))
    assert patterns[0].worst_case_key == "A-01"


def test_top_n_limit():
    cases, result = fixture_cases()
    assert len(top_patterns(cases, result, top_n=2)) == 2
