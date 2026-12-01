"""验收第 2 条：生成的模式名称超过 40 字时被截断或重试（mock 测试）。

三个场景（对应需求原文「超过 40 字时被截断或重试」）：
  38 字 → 不重试，truncated=false
  41 字 → 断言重试一次，且第二次请求里带上了「上次 41 字」的提示
  45 字（重试后仍超） → 断言最终长度 ≤40、truncated=true、raw_len==45
另外覆盖说明文字 120 字上限与提示词版本号记录。
"""
from __future__ import annotations

from failures.naming import NAME_LIMIT, NOTE_LIMIT, PROMPT_VERSION, MockNamer, split_reply

BASE = "入库前必填字段校验缺失与默认值回填顺序错误导致整批回滚"  # 28 字
PAD = "导致下游任务重复触发告警未落盘与人工复核缺失" * 4


def make(n: int) -> str:
    text = BASE + PAD
    assert len(text) >= n
    return text[:n]


NAME_38 = make(38)
NAME_41 = make(41)
NAME_45 = make(45)


def test_lengths_are_as_designed():
    assert len(NAME_38) == 38
    assert len(NAME_41) == 41
    assert len(NAME_45) == 45


def test_short_name_no_retry():
    namer = MockNamer(["名称：%s\n说明：字段校验顺序问题。" % NAME_38])
    res = namer.name_pattern("digest", ["sample"])
    assert res.name == NAME_38
    assert res.attempts == 1
    assert res.truncated is False
    assert res.raw_len == 38
    assert len(namer.requests) == 1


def test_over_limit_triggers_retry():
    namer = MockNamer([
        "名称：%s" % NAME_41,
        "名称：%s" % NAME_38,
    ])
    res = namer.name_pattern("digest", ["sample"])
    assert len(namer.requests) == 2, "超限必须重试一次"
    assert "41" in namer.requests[1]["hint"], "重试请求里应带上上次字数"
    assert res.name == NAME_38
    assert res.attempts == 2
    assert res.truncated is False


def test_still_over_limit_is_truncated():
    namer = MockNamer([
        "名称：%s" % NAME_45,
        "名称：%s" % NAME_45,
    ])
    res = namer.name_pattern("digest", ["sample"])
    assert len(namer.requests) == 2
    assert len(res.name) <= NAME_LIMIT
    assert res.truncated is True
    assert res.raw_len == 45


def test_note_capped_at_120():
    long_note = "说明：" + "这是一段很长的说明文字" * 20
    namer = MockNamer(["名称：%s\n%s" % (NAME_38, long_note)])
    res = namer.name_pattern("digest", ["sample"])
    assert len(res.note) <= NOTE_LIMIT


def test_prompt_version_recorded():
    namer = MockNamer(["名称：%s" % NAME_38])
    res = namer.name_pattern("digest", ["sample"])
    assert res.prompt_version == PROMPT_VERSION == "v1.2"


def test_reply_parsing_variants():
    assert split_reply("名称：A\n说明：B") == ("A", "B")
    assert split_reply('{"name": "A", "note": "B"}') == ("A", "B")
    assert split_reply("  1. 「A」  \n说明：B") == ("A", "B")
