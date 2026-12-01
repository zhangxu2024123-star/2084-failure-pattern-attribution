"""失败用例读取与失败描述压缩（交付物第 1 项）。

把每条失败用例压成不超过 300 字的失败描述：未命中的要点文本、违规项类型、
工具、tag、被测输出摘要。描述是后续向量化与聚类的唯一输入。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

MAX_DESCRIPTION_CHARS = 300
OUTPUT_HEAD_CHARS = 90

SEVERITIES = ("critical", "high", "medium", "low")


@dataclass(frozen=True)
class FailureCase:
    """一条失败用例。label 仅供测试计算 ARI，不进入任何特征。"""

    case_key: str
    tool: str
    tag: str
    violation_types: tuple[str, ...]
    missed_points: tuple[str, ...]
    output: str
    severity: str
    label: str = ""

    def description(self) -> str:
        """压成 ≤300 字。超出按「输出摘要 → 未命中要点」顺序截，不截掉工具与违规类型。"""
        missed = "；".join(self.missed_points) if self.missed_points else "无"
        violation = "/".join(self.violation_types) if self.violation_types else "无"
        head = "[%s] tag=%s | 未命中：%s | 违规：%s | 输出：%s" % (
            self.tool,
            self.tag,
            missed,
            violation,
            self._output_head(),
        )
        return _clip(head, MAX_DESCRIPTION_CHARS)

    def _output_head(self) -> str:
        flat = " ".join(self.output.split())
        return _clip(flat, OUTPUT_HEAD_CHARS)

    def worst_severity(self) -> str:
        """本条用例自身的严重度；簇级别的「最严重」由 rank.worst_severity 统一取。"""
        return self.severity


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    # 不输出省略号，按字符硬截，由调用方保证语义完整
    return text[:limit].rstrip("；，,;、/ |")


def load_cases(path: str | Path) -> list[FailureCase]:
    """读取 jsonl。缺字段时给出空元组，不抛异常，避免一条坏数据毁掉整批。"""
    rows: list[FailureCase] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        rows.append(
            FailureCase(
                case_key=str(raw["case_key"]),
                tool=str(raw.get("tool") or "unknown"),
                tag=str(raw.get("tag") or "-"),
                violation_types=tuple(raw.get("violation_types") or ()),
                missed_points=tuple(raw.get("missed_points") or ()),
                output=str(raw.get("output") or ""),
                severity=str(raw.get("severity") or "medium"),
                label=str(raw.get("label") or ""),
            )
        )
    return rows


def describe_all(cases: Iterable[FailureCase]) -> list[str]:
    return [c.description() for c in cases]


def labels_of(cases: Sequence[FailureCase]) -> list[str]:
    """真实标签；为空表示这份数据不是带标注的评测集。"""
    return [c.label for c in cases]


def group_labels(cases: Sequence[FailureCase]) -> Iterator[tuple[str, int]]:
    counts: dict[str, int] = {}
    for c in cases:
        counts[c.label] = counts.get(c.label, 0) + 1
    yield from sorted(counts.items())
