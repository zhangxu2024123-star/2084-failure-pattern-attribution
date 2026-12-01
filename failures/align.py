"""月度对齐：与上月失败模式按簇中心余弦对齐（交付物第 5 项）。

规则（与本单需求逐字对应）：
  余弦 ≥ 0.85 → 视为同一模式，标 continued，继承上月 pattern_id；
  余弦 < 0.85 → 标 new，分配新 id；
  上月有、本月没有任何簇匹配上 → 标 gone。

阈值是常量 MONTH_ALIGN_THRESHOLD，恰好等于 0.85 时按「同一模式」处理（含边界）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

MONTH_ALIGN_THRESHOLD = 0.85
STATUS_NEW = "new"
STATUS_CONTINUED = "continued"
STATUS_GONE = "gone"


@dataclass
class PrevPattern:
    pattern_id: str
    name: str
    center: np.ndarray


@dataclass
class Alignment:
    cluster_id: int
    pattern_id: str
    status: str
    matched_pattern_id: str | None
    similarity: float | None
    name: str = ""


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, float(np.dot(a, b) / denom)))


def load_prev_patterns(path: str | Path) -> list[PrevPattern]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("patterns", raw) if isinstance(raw, dict) else raw
    out: list[PrevPattern] = []
    for row in rows:
        out.append(
            PrevPattern(
                pattern_id=str(row["pattern_id"]),
                name=str(row.get("name") or ""),
                center=np.asarray(row["center"], dtype=np.float64),
            )
        )
    return out


def save_prev_patterns(path: str | Path, rows: Sequence[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({"threshold": MONTH_ALIGN_THRESHOLD, "patterns": list(rows)},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def align(
    current_centers: Mapping[int, np.ndarray],
    prev_patterns: Sequence[PrevPattern],
    month_tag: str = "M00",
    threshold: float = MONTH_ALIGN_THRESHOLD,
) -> tuple[dict[int, Alignment], list[dict]]:
    """返回（本月每个簇的对齐结果，已消失的上月模式列表）。

    一对一贪心匹配：先算全部（本月簇, 上月模式）相似度，按相似度降序配对，
    每对相似度 ≥ 阈值才成立，且任一侧只能用一次。这样不会出现两个簇抢同一个上月模式。
    """
    pairs: list[tuple[float, int, PrevPattern]] = []
    best_of: dict[int, float] = {}
    for cid in sorted(current_centers):
        center = current_centers[cid]
        best = -1.0
        for prev in prev_patterns:
            sim = _cosine(center, prev.center)
            best = max(best, sim)
            pairs.append((sim, cid, prev))
        best_of[cid] = best
    pairs.sort(key=lambda t: (-t[0], t[1], t[2].pattern_id))

    matched: dict[int, tuple[PrevPattern, float]] = {}
    used_prev: set[str] = set()
    for sim, cid, prev in pairs:
        if sim < threshold or cid in matched or prev.pattern_id in used_prev:
            continue
        matched[cid] = (prev, sim)
        used_prev.add(prev.pattern_id)

    results: dict[int, Alignment] = {}
    fresh = 0
    for cid in sorted(current_centers):
        if cid in matched:
            prev, sim = matched[cid]
            results[cid] = Alignment(
                cluster_id=cid,
                pattern_id=prev.pattern_id,
                status=STATUS_CONTINUED,
                matched_pattern_id=prev.pattern_id,
                similarity=round(sim, 4),
            )
        else:
            fresh += 1
            best = best_of.get(cid, -1.0)
            results[cid] = Alignment(
                cluster_id=cid,
                pattern_id="PAT-%s-%02d" % (month_tag, fresh),
                status=STATUS_NEW,
                matched_pattern_id=None,
                similarity=round(best, 4) if best >= 0 else None,
            )

    gone: list[dict] = []
    for p in prev_patterns:
        if p.pattern_id in used_prev:
            continue
        # 没被一对一配对不等于消失：可能只是同月里同一模式的另一簇，已经并进某个本月簇。
        # 只有「与本月任何簇的相似度都低于阈值」才算已消失。
        best_any = max((_cosine(c, p.center) for c in current_centers.values()), default=-1.0)
        if best_any >= threshold:
            continue
        gone.append({"pattern_id": p.pattern_id, "name": p.name, "status": STATUS_GONE})
    return results, gone
