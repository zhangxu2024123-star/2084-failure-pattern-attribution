"""排序：score = 簇大小 × 严重度权重，全部由程序计算（交付物第 4 项）。

模型给的名称与说明不进入排序键，也不参与任何算术。
权重表只从 schemas/severity_weights.json 读，文件名与路径固定，便于审计。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .cluster import ClusterResult
from .loader import SEVERITIES, FailureCase

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "schemas" / "severity_weights.json"
SEVERITY_RANK = {name: idx for idx, name in enumerate(SEVERITIES)}


def load_weights(path: Path | None = None) -> dict[str, float]:
    raw = json.loads((path or WEIGHTS_PATH).read_text(encoding="utf-8"))
    missing = [s for s in SEVERITIES if s not in raw]
    if missing:
        raise ValueError("权重表缺少级别：%s" % ", ".join(missing))
    return {k: float(raw[k]) for k in SEVERITIES}


def cluster_severity(cases: Sequence[FailureCase]) -> str:
    """簇的严重度 = 出现次数最多的那一级（众数），同票时取更严重的一级。

    不用「簇内最严重」：_cluster 里只要有一条 critical，五十条 medium 也会被判 critical，
    排序会退化成只按簇大小排。
    """
    counts: dict[str, int] = {}
    for c in cases:
        counts[c.severity] = counts.get(c.severity, 0) + 1
    if not counts:
        return "medium"
    return min(
        counts.items(),
        key=lambda kv: (-kv[1], SEVERITY_RANK.get(kv[0], len(SEVERITIES))),
    )[0]


# 兼容旧名字
worst_severity = cluster_severity


@dataclass
class RankedPattern:
    cluster_id: int
    size: int
    severity: str
    score: float
    worst_case_key: str
    member_keys: list[str]


def score_clusters(
    cases: Sequence[FailureCase],
    result: ClusterResult,
    weights: Mapping[str, float] | None = None,
) -> list[RankedPattern]:
    weights = dict(weights or load_weights())
    ranked: list[RankedPattern] = []
    for cid in result.clusters:
        members = [cases[i] for i in result.members(cid)]
        if not members:
            continue
        sev = worst_severity(members)
        size = len(members)
        ranked.append(
            RankedPattern(
                cluster_id=cid,
                size=size,
                severity=sev,
                score=size * float(weights[sev]),
                worst_case_key=min(c.case_key for c in members),
                member_keys=[c.case_key for c in members],
            )
        )
    return ranked


def order(ranked: Iterable[RankedPattern]) -> list[RankedPattern]:
    """排序键：分数降序 → 簇大小降序 → 最小 case_key 升序（保证同分可复现）。"""
    return sorted(ranked, key=lambda p: (-p.score, -p.size, p.worst_case_key))


def top_patterns(
    cases: Sequence[FailureCase],
    result: ClusterResult,
    top_n: int = 5,
    weights: Mapping[str, float] | None = None,
) -> list[RankedPattern]:
    return order(score_clusters(cases, result, weights))[:top_n]
