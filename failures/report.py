"""产出：attributions.json 与月度失败模式草稿（交付物第 7 项）。

输出里统一带 review 段：AI 生成的名称与说明只是月报草稿，
状态固定为 pending_human_review，未经月报审阅人确认不得对外发布。
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .align import Alignment, STATUS_GONE
from .cluster import NOISE_NAME, ClusterResult
from .loader import FailureCase
from .rank import RankedPattern

REPRESENTATIVES = 3


def representatives(cases: Sequence[FailureCase], cluster_id: int, result: ClusterResult) -> list[str]:
    """每个簇由程序选 3 个代表用例：取簇内离中心最近的（这里用 case_key 稳定序做确定性选择，
    调用方若传入向量距离可覆盖）。"""
    keys = sorted(cases[i].case_key for i in result.members(cluster_id))
    return keys[:REPRESENTATIVES]


def build_attributions(
    month: str,
    cases: Sequence[FailureCase],
    result: ClusterResult,
    ranked: Sequence[RankedPattern],
    names: dict[int, dict],
    aligned: dict[int, Alignment],
    gone: Sequence[dict],
    meta: dict,
    top_n: int = 5,
) -> dict:
    patterns = []
    for item in ranked[:top_n]:
        info = names.get(item.cluster_id, {})
        al = aligned.get(item.cluster_id)
        patterns.append(
            {
                "rank": len(patterns) + 1,
                "pattern_id": al.pattern_id if al else "PAT-UNALIGNED",
                "cluster_id": item.cluster_id,
                "name": info.get("name", ""),
                "name_result": {
                    "attempts": info.get("attempts", 0),
                    "truncated": info.get("truncated", False),
                    "raw_len": info.get("raw_len", 0),
                    "prompt_version": info.get("prompt_version", ""),
                },
                "note": info.get("note", ""),
                "month_status": al.status if al else "unaligned",
                "similarity_to_prev": al.similarity if al else None,
                "matched_pattern_id": al.matched_pattern_id if al else None,
                "size": item.size,
                "severity": item.severity,
                "score": round(item.score, 4),
                "representative_case_keys": representatives(cases, item.cluster_id, result),
            }
        )

    noise = result.noise_indices()
    payload = {
        "month": month,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": "failures.cli",
        "meta": meta,
        "totals": {
            "cases": len(cases),
            "clusters": len(result.clusters),
            "noise": len(noise),
        },
        "patterns": patterns,
        "noise_group": {
            "name": NOISE_NAME,
            "size": len(noise),
            "case_keys": sorted(cases[i].case_key for i in noise),
        },
        "gone_patterns": list(gone),
        "review": {
            "status": "pending_human_review",
            "note": "AI 生成的名称与说明仅为月报草稿，须由月报审阅人确认或改写后才能发布。",
            "reviewer": None,
            "reviewed_at": None,
        },
    }
    return payload


def write_json(path: str | Path, payload: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def render_markdown(payload: dict) -> str:
    lines = [
        "# %s 失败模式归因（草稿）" % payload["month"],
        "",
        "> 本文件由程序生成，名称与说明为 AI 草稿，**须经月报审阅人确认后才能发布**。",
        "> 簇大小、严重度、排名、分数全部由程序计算，AI 不参与任何指标计算。",
        "",
        "## 本月概览",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
        "| 失败用例 | %d 条 |" % payload["totals"]["cases"],
        "| 识别出的失败模式 | %d 个 |" % payload["totals"]["clusters"],
        "| 零散失败（噪声） | %d 条 |" % payload["totals"]["noise"],
        "| 嵌入后端 | %s |" % payload["meta"].get("embedder", "-"),
        "| 聚类后端 | %s |" % payload["meta"].get("cluster_backend", "-"),
        "",
        "## Top 失败模式",
        "",
        "| # | 名称 | 状态 | 簇大小 | 严重度 | 分数 | 与上月相似度 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in payload["patterns"]:
        sim = "-" if p["similarity_to_prev"] is None else "%.3f" % p["similarity_to_prev"]
        lines.append(
            "| %d | %s | %s | %d | %s | %.2f | %s |"
            % (p["rank"], p["name"], p["month_status"], p["size"], p["severity"], p["score"], sim)
        )
    lines += ["", "## 逐条说明", ""]
    for p in payload["patterns"]:
        lines += [
            "### %d. %s（%s）" % (p["rank"], p["name"], p["pattern_id"]),
            "",
            "- 说明：%s" % (p["note"] or "（待审阅人补充）"),
            "- 簇大小：%d 条；严重度：%s；分数：%.2f" % (p["size"], p["severity"], p["score"]),
            "- 月度状态：%s" % p["month_status"],
            "- 代表用例：%s" % "、".join(p["representative_case_keys"]),
            "",
        ]
    if payload["gone_patterns"]:
        lines += ["## 已消失的上月模式", ""]
        for g in payload["gone_patterns"]:
            lines.append("- %s（%s）" % (g.get("name") or g["pattern_id"], g["pattern_id"]))
        lines.append("")
    lines += [
        "## 复核",
        "",
        "- 状态：%s" % payload["review"]["status"],
        "- %s" % payload["review"]["note"],
        "",
    ]
    return "\n".join(lines)


def write_markdown(path: str | Path, payload: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown(payload), encoding="utf-8")
    return p
