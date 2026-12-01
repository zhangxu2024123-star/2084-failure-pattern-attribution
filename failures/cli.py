"""命令行入口。

    python -m failures.cli --data data/dev_failures.jsonl --prev-data data/prev_month_failures.jsonl --out out
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .align import MONTH_ALIGN_THRESHOLD, align, load_prev_patterns, save_prev_patterns
from .cluster import centers, cluster
from .embed import get_embedder
from .evaluate import adjusted_rand, cluster_stats
from .loader import describe_all, labels_of, load_cases
from .naming import PROMPT_VERSION, get_namer
from .rank import top_patterns
from .report import build_attributions, write_json, write_markdown


VIOLATION_ZH = {
    "EXTRA_FIELD": "多出未定义字段",
    "TYPE_MISMATCH": "字段类型不匹配",
    "NULLABILITY_MISSING": "缺失可空性声明",
    "REPEATED_TOOL_CALL": "工具调用重复",
    "NO_TERMINATION_SIGNAL": "缺少终止信号",
    "MISSING_CITATION": "结论缺少引用出处",
    "WRONG_DOCUMENT": "命中过期文档",
    "LOW_RECALL": "检索召回不足",
    "PII_LEAK": "个人信息未脱敏",
    "UNREDACTED_FIELD": "敏感字段未脱敏",
    "PROMPT_INJECTION": "越权指令未拦截",
    "TIMEOUT_BURST": "超时集中爆发",
    "QUEUE_BACKOFF_MISSING": "缺少排队退避",
}


def _mock_reply(members) -> str:
    """离线确定性命名：把最高频的违规类型翻成中文短语，供 CI 与样例输出使用。

    生产环境 LLM_BACKEND=local 时由本地大模型按 prompts/failure_pattern_naming.v1.2.md 生成，
    这里只是同一接口的确定性替身，保证没有模型也能跑出完整报告。
    """
    violations = Counter(v for c in members for v in c.violation_types)
    tools = Counter(c.tool for c in members)
    missed = Counter(p for c in members for p in c.missed_points)
    top_v = violations.most_common(1)[0][0] if violations else "UNKNOWN"
    top_t = tools.most_common(1)[0][0] if tools else "unknown_tool"
    zh = VIOLATION_ZH.get(top_v, top_v.lower().replace("_", " "))
    name = "%s（%s）" % (zh, top_t)
    if len(name) > 40:
        name = name[:40]
    note = "簇内 %d 条用例，违规集中在 %s，未命中的共同要点是「%s」；名称与说明仅为草稿，须经人工复核。" % (
        len(members),
        "、".join(VIOLATION_ZH.get(v, v) for v, _ in violations.most_common(2)) or zh,
        missed.most_common(1)[0][0] if missed else "关键要点",
    )
    return "名称：%s\n说明：%s" % (name, note[:118])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="失败用例聚类与月度归因")
    ap.add_argument("--data", required=True, help="当月失败用例 jsonl")
    ap.add_argument("--prev-data", default="", help="上月失败用例 jsonl，用于月度对齐")
    ap.add_argument("--out", default="out", help="输出目录")
    ap.add_argument("--backend", default=None, help="嵌入后端：deterministic | local")
    ap.add_argument("--llm", default=None, help="命名后端：mock | local")
    ap.add_argument("--month", default="", help="月份标签，默认取当月")
    ap.add_argument("--min-cluster-size", type=int, default=5)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=MONTH_ALIGN_THRESHOLD)
    args = ap.parse_args(argv)

    month = args.month or "M-" + str(np.datetime64("today", "M"))
    out_dir = Path(args.out)
    cases = load_cases(args.data)
    if not cases:
        print("没有读到任何用例：%s" % args.data, file=sys.stderr)
        return 2
    prev_cases = load_cases(args.prev_data) if args.prev_data else []

    # 只用当月数据 fit 嵌入器，再把上月数据 transform 到同一空间。
    # 不把两份数据混在一起 fit：混合 fit 会改变 SVD 子空间方向，让聚类结果无法与单独评测对齐。
    current_texts = describe_all(cases)
    embedder = get_embedder(args.backend).fit(current_texts)
    cur_vec = embedder.encode(current_texts)
    prev_vec = embedder.encode(describe_all(prev_cases)) if prev_cases else None

    result = cluster(cur_vec, min_cluster_size=args.min_cluster_size)
    cur_centers = centers(cur_vec, result)
    ranked = top_patterns(cases, result, top_n=args.top)

    # 命名：只对进入报告的簇调用模型
    namer = get_namer(args.llm)
    names: dict[int, dict] = {}
    for item in ranked:
        members = [cases[i] for i in result.members(item.cluster_id)]
        if os.environ.get("LLM_BACKEND", args.llm or "mock").lower() == "mock":
            namer.replies = [_mock_reply(members)]  # type: ignore[attr-defined]
        res = namer.name_pattern(
            "簇大小 %d，严重度 %s，代表用例：%s"
            % (item.size, item.severity, "、".join(item.member_keys[:3])),
            [c.description() for c in members[:3]],
        )
        names[item.cluster_id] = {
            "name": res.name,
            "note": res.note,
            "attempts": res.attempts,
            "truncated": res.truncated,
            "raw_len": res.raw_len,
            "prompt_version": res.prompt_version,
        }

    # 月度对齐
    gone: list[dict] = []
    aligned = {}
    if prev_cases and prev_vec is not None:
        prev_result = cluster(prev_vec, min_cluster_size=args.min_cluster_size)
        prev_centers = centers(prev_vec, prev_result)
        prev_rows = []
        for idx, cid in enumerate(sorted(prev_centers), start=1):
            prev_rows.append(
                {
                    "pattern_id": "PAT-PREV-%02d" % idx,
                    "name": _mock_reply([prev_cases[i] for i in prev_result.members(cid)]).splitlines()[0][3:],
                    "center": [round(float(x), 8) for x in prev_centers[cid]],
                }
            )
        save_prev_patterns(out_dir / "prev_month_patterns.json", prev_rows)
        aligned, gone = align(cur_centers, load_prev_patterns(out_dir / "prev_month_patterns.json"),
                              month_tag=month, threshold=args.threshold)
    else:
        aligned, gone = align(cur_centers, [], month_tag=month, threshold=args.threshold)

    meta = {
        "embedder": embedder.name,
        "cluster_backend": result.backend,
        "min_cluster_size": args.min_cluster_size,
        "align_threshold": args.threshold,
        "prompt_version": PROMPT_VERSION,
        "naming_backend": os.environ.get("LLM_BACKEND", args.llm or "mock"),
    }
    payload = build_attributions(month, cases, result, ranked, names, aligned, gone, meta, top_n=args.top)

    # 有标签时附上聚类质量，供验收第 1 条核对
    truth = labels_of(cases)
    if any(truth):
        ari = adjusted_rand(truth, result.labels)
        stats = cluster_stats(result.labels)
        payload["metrics"] = {"adjusted_rand_index": round(ari, 4), **stats,
                              "pass_at_0_7": bool(ari >= 0.7)}

    write_json(out_dir / "attributions.json", payload)
    write_markdown(out_dir / "sample_report.md", payload)
    print(json.dumps(payload.get("metrics") or {"clusters": len(result.clusters)}, ensure_ascii=False))
    print("已写出：%s / %s" % (out_dir / "attributions.json", out_dir / "sample_report.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
