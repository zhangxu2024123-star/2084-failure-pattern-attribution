"""失败模式命名：调用本地大模型，40 字 / 120 字硬约束在程序侧兜住（交付物第 3 项）。

约束不靠模型自觉：
  1. 先按模板要求「≤40 个汉字、只给名称不给句子」；
  2. 拿到回复先算长度，超限就带「上次 N 字，必须 ≤40 字，只输出名称」重试一次；
  3. 仍超限则硬截到 40 字，并在结果里写 truncated=True、raw_len=<原始长度>。

模型地址只从环境变量 LLM_BASE_URL 读；LLM_BACKEND=mock 时走确定性桩，供 CI 与测试使用。
提示词模板文件名带版本号，版本号写进每次结果，便于月报追溯。
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

NAME_LIMIT = 40
NOTE_LIMIT = 120
PROMPT_VERSION = "v1.2"
PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / (
    "failure_pattern_naming.%s.md" % PROMPT_VERSION
)


@dataclass
class NamingResult:
    name: str
    note: str
    attempts: int
    truncated: bool
    raw_len: int
    prompt_version: str = PROMPT_VERSION


class Namer(Protocol):
    def name_pattern(self, cluster_digest: str, samples: Sequence[str]) -> NamingResult:
        ...


def _truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit]


def _clean(text: str) -> str:
    """去掉模型爱加的前后缀：引号、书名号、序号、结尾句号。"""
    text = text.strip()
    text = re.sub(r"^[\s\"'“”‘’《》「」【】\[\]0-9.、:：-]+", "", text)
    text = re.sub(r"[\s\"'“”‘’《》「」【】]+$", "", text)
    return text.strip("。 ;；,，")


def split_reply(reply: str) -> tuple[str, str]:
    """兼容「名称：X / 说明：Y」与纯 JSON 两种回复。"""
    text = reply.strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            return _clean(str(obj.get("name", ""))), _clean(str(obj.get("note", "")))
        except json.JSONDecodeError:
            pass
    name, note = "", ""
    for line in text.splitlines():
        flat = line.strip()
        if flat.startswith(("名称", "name", "Name")):
            name = flat.split("：", 1)[-1].split(":", 1)[-1]
        elif flat.startswith(("说明", "note", "Note")):
            note = flat.split("：", 1)[-1].split(":", 1)[-1]
    if not name:
        name = text.splitlines()[0] if text.splitlines() else ""
    return _clean(name), _clean(note)


def ask_with_retry(
    ask: Callable[[str, Sequence[str], str], str],
    cluster_digest: str,
    samples: Sequence[str],
    limit: int = NAME_LIMIT,
) -> NamingResult:
    """两轮：第一轮直说；超限第二轮带长度提示重试；仍超限硬截并标记。

    第二轮提示里带上「上次 N 字」，测试可据此断言重试确实发生。
    """
    attempts = 0
    raw, note = "", ""
    for attempt in range(2):
        attempts += 1
        hint = ""
        if attempt == 1:
            hint = "上次 %d 字，超过 %d 字上限，必须 ≤%d 字，只输出名称。" % (len(raw), limit, limit)
        reply = ask(cluster_digest, samples, hint)
        raw, note = split_reply(reply)
        if len(raw) <= limit:
            return NamingResult(name=raw, note=_truncate(note, NOTE_LIMIT), attempts=attempts,
                                truncated=False, raw_len=len(raw))
    return NamingResult(name=_truncate(raw, limit), note=_truncate(note, NOTE_LIMIT),
                        attempts=attempts, truncated=True, raw_len=len(raw))


class LocalNamer:
    """OpenAI 兼容 /chat/completions。"""

    def __init__(self, timeout: float = 60.0) -> None:
        base = (os.environ.get("LLM_BASE_URL") or "").rstrip("/")
        if not base:
            raise RuntimeError("LLM_BACKEND=local 时必须设置 LLM_BASE_URL")
        if "://" in base and not base.startswith(
            ("http://127.0.0.1", "http://localhost", "http://10.", "http://192.168.")
        ):
            raise RuntimeError("LLM_BASE_URL 指向非内网地址，本项目禁止境外接口")
        self.url = base + "/chat/completions"
        self.model = os.environ.get("LLM_MODEL", "qwen2.5-14b-instruct")
        self.timeout = timeout

    def _ask(self, cluster_digest: str, samples: Sequence[str], hint: str) -> str:
        template = PROMPT_PATH.read_text(encoding="utf-8")
        user = template.replace("{{CLUSTER_DIGEST}}", cluster_digest).replace(
            "{{SAMPLES}}", "\n".join("- %s" % s for s in samples)
        )
        if hint:
            user += "\n\n重试要求：" + hint
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "你是失败模式命名助手，只输出要求格式，不解释。"},
                {"role": "user", "content": user},
            ],
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    def name_pattern(self, cluster_digest: str, samples: Sequence[str]) -> NamingResult:
        return ask_with_retry(self._ask, cluster_digest, samples)


class MockNamer:
    """确定性桩：按脚本顺序返回预设回复，并记录每次请求（含重试提示），供测试断言。"""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, str]] = []

    def _ask(self, cluster_digest: str, samples: Sequence[str], hint: str) -> str:
        self.requests.append({"digest": cluster_digest, "hint": hint})
        idx = min(len(self.requests) - 1, len(self.replies) - 1)
        return self.replies[idx] if self.replies else "未命名模式"

    def name_pattern(self, cluster_digest: str, samples: Sequence[str]) -> NamingResult:
        return ask_with_retry(self._ask, cluster_digest, samples)


def get_namer(backend: str | None = None, replies: Sequence[str] | None = None) -> Namer:
    backend = (backend or os.environ.get("LLM_BACKEND") or "mock").lower()
    if backend == "local":
        return LocalNamer()
    if backend == "mock":
        return MockNamer(replies or ["未命名模式"])
    raise ValueError("未知 LLM_BACKEND：%s" % backend)
