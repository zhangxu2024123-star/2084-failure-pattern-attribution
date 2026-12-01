"""验收第 3 条：与上月对齐能正确标出新出现、持续、已消失三种状态（夹具测试）。

夹具用二维单位向量构造，相似度可手算，不依赖任何模型或数据文件。
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from failures.align import (
    MONTH_ALIGN_THRESHOLD,
    STATUS_CONTINUED,
    STATUS_GONE,
    STATUS_NEW,
    PrevPattern,
    align,
)

PREV = [
    PrevPattern(pattern_id="PAT-A", name="字段校验缺失", center=np.array([1.0, 0.0])),
    PrevPattern(pattern_id="PAT-B", name="终止条件缺失", center=np.array([0.0, 1.0])),
    PrevPattern(pattern_id="PAT-C", name="超时未退避", center=np.array([-1.0, 0.0])),
]

# 与 [1,0] 的余弦恰为 0.85：0.85^2 + 0.5268^2 ≈ 1，落在阈值边界上
BOUNDARY = np.array([0.85, math.sqrt(1 - 0.85 ** 2)])


def test_three_states_are_labeled():
    current = {
        0: np.array([1.0, 0.0]),      # 与 PAT-A 完全相同 → continued
        1: np.array([0.0, 1.0]),      # 与 PAT-B 完全相同 → continued
        2: np.array([0.6, 0.8]),      # 与两条都 <0.85 → new
    }
    aligned, gone = align(current, PREV, month_tag="M-2026-12")

    assert aligned[0].status == STATUS_CONTINUED
    assert aligned[0].pattern_id == "PAT-A"
    assert aligned[0].similarity == 1.0

    assert aligned[1].status == STATUS_CONTINUED
    assert aligned[1].pattern_id == "PAT-B"

    assert aligned[2].status == STATUS_NEW
    assert aligned[2].matched_pattern_id is None
    assert aligned[2].pattern_id.startswith("PAT-M-2026-12-")

    assert [g["pattern_id"] for g in gone] == ["PAT-C"]
    assert gone[0]["status"] == STATUS_GONE


def test_boundary_is_inclusive():
    current = {0: BOUNDARY}
    aligned, _ = align(current, PREV[:1], threshold=MONTH_ALIGN_THRESHOLD)
    assert aligned[0].similarity == pytest.approx(0.85, abs=1e-6)
    assert aligned[0].status == STATUS_CONTINUED, "余弦恰为 0.85 时按同一模式处理"


def test_below_threshold_is_new():
    just_below = np.array([0.84, math.sqrt(1 - 0.84 ** 2)])
    aligned, gone = align({0: just_below}, PREV[:1])
    assert aligned[0].status == STATUS_NEW
    assert aligned[0].similarity == pytest.approx(0.84, abs=1e-6)
    assert gone and gone[0]["pattern_id"] == "PAT-A"


def test_gone_only_for_unmatched_prev():
    current = {0: np.array([1.0, 0.0]), 1: np.array([0.0, 1.0]), 2: np.array([-1.0, 0.0])}
    aligned, gone = align(current, PREV)
    assert gone == [], "三条上月模式都被匹配上时不应有 gone"


def test_one_to_one_matching():
    """两个本月簇都最像 PAT-A 时，只有一个能継承它，另一个必须判 new。"""
    current = {
        0: np.array([1.0, 0.0]),
        1: np.array([0.95, math.sqrt(1 - 0.95 ** 2)]),
    }
    aligned, gone = align(current, PREV[:1])
    statuses = sorted(a.status for a in aligned.values())
    assert statuses == [STATUS_CONTINUED, STATUS_NEW]
    assert aligned[0].pattern_id == "PAT-A"
    assert gone == []
