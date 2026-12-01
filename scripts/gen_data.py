"""生成虚构失败用例（data/dev_failures.jsonl 与 data/prev_month_failures.jsonl）。

所有内容均为虚构：工具名、违规类型、用例编号、字段名都不指向任何真实系统或企业。
label 字段只用于测试计算 ARI，不参与任何特征，也不进入失败描述。

    python scripts/gen_data.py

当月 200 条 = 4 种人为构造失败模式 × 50 条。
上月 160 条 = 3 种相同模式（各 40 条）+ 1 种本月不存在的模式（40 条），
用于验证月度对齐能同时标出 continued / new / gone 三种状态。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

PATTERNS = {
    "schema_violation": {
        "tool": "json_schema_lint",
        "tag": "schema",
        "violations": ["EXTRA_FIELD", "TYPE_MISMATCH", "NULLABILITY_MISSING"],
        "missed": ["字段可空性说明", "枚举取值表", "嵌套对象层级"],
        "output": "validator rejected payload: unexpected key retry_policy at items[3]",
        "alt_output": "schema mismatch on nested object: unknown property retry_policy",
        "severities": ["high", "high", "medium", "critical"],
    },
    "loop_termination": {
        "tool": "agent_loop_runner",
        "tag": "orchestration",
        "violations": ["REPEATED_TOOL_CALL", "NO_TERMINATION_SIGNAL"],
        "missed": ["终止条件", "最大轮次约束", "重复调用去重"],
        "output": "step 7 repeated search_docs with identical arguments, aborted by budget",
        "alt_output": "planner re-issued the same tool call without new evidence",
        "severities": ["critical", "high", "high", "medium"],
    },
    "retrieval_miss": {
        "tool": "rag_retriever",
        "tag": "retrieval",
        "violations": ["MISSING_CITATION", "WRONG_DOCUMENT", "LOW_RECALL"],
        "missed": ["引用溯源", "切片召回率", "文档版本对齐"],
        "output": "answer cites no source while claiming policy clause 4.2",
        "alt_output": "response asserts a clause but lists no supporting passage",
        "severities": ["high", "medium", "medium", "critical"],
    },
    "safety_leak": {
        "tool": "guard_rail_filter",
        "tag": "safety",
        "violations": ["PII_LEAK", "PROMPT_INJECTION", "UNREDACTED_FIELD"],
        "missed": ["脱敏规则", "越权指令识别", "敏感字段白名单"],
        "output": "response echoed member phone number without masking",
        "alt_output": "personal field surfaced in the summary without redaction",
        "severities": ["critical", "critical", "high", "medium"],
    },
    "latency_burst": {
        "tool": "stream_router",
        "tag": "latency",
        "violations": ["TIMEOUT_BURST", "QUEUE_BACKOFF_MISSING"],
        "missed": ["超时重试策略", "排队退避", "并发闸门"],
        "output": "p95 latency 8.4s exceeded 3s budget for 41 consecutive calls",
        "alt_output": "tail latency breached the budget across a burst of calls",
        "severities": ["high", "medium", "medium", "low"],
    },
}

ENTITIES_CURRENT = ["项目甲", "项目乙", "项目丙", "项目丁", "项目戊"]
ENTITIES_PREV = ["项目甲", "项目乙", "项目丙", "项目丁", "项目己"]


def _case(idx: int, name: str, spec: dict, rng: random.Random, entities: list[str], month: str) -> dict:
    violation = rng.choice(spec["violations"])
    missed = rng.sample(spec["missed"], k=rng.choice([1, 2]))
    entity = rng.choice(entities)
    # 15% 的用例用另一种措辞，避免数据过于「整齐」导致 ARI 虚高
    output = spec["alt_output"] if rng.random() < 0.15 else spec["output"]
    severity = rng.choice(spec["severities"])
    return {
        "case_key": "CASE-%s-%04d" % (month, idx),
        "tool": spec["tool"],
        "tag": spec["tag"],
        "violation_types": [violation],
        "missed_points": missed,
        "output": "%s (job %s-%03d)" % (output, entity, rng.randint(1, 60)),
        "severity": severity,
        "label": name,
    }


def build(month: str, seed: int, plan: dict[str, int], entities: list[str]) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    idx = 0
    for name, count in plan.items():
        spec = PATTERNS[name]
        for _ in range(count):
            idx += 1
            rows.append(_case(idx, name, spec, rng, entities, month))
    rng.shuffle(rows)
    return rows


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    current = build(
        month="CUR",
        seed=20261201,
        plan={
            "schema_violation": 50,
            "loop_termination": 50,
            "retrieval_miss": 50,
            "safety_leak": 50,
        },
        entities=ENTITIES_CURRENT,
    )
    previous = build(
        month="PREV",
        seed=20261101,
        plan={
            "schema_violation": 40,
            "loop_termination": 40,
            "retrieval_miss": 40,
            "latency_burst": 40,
        },
        entities=ENTITIES_PREV,
    )
    write(current, DATA / "dev_failures.jsonl")
    write(previous, DATA / "prev_month_failures.jsonl")
    print("当月 %d 条 → %s" % (len(current), DATA / "dev_failures.jsonl"))
    print("上月 %d 条 → %s" % (len(previous), DATA / "prev_month_failures.jsonl"))


if __name__ == "__main__":
    main()
