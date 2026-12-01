"""向量化：本地嵌入模型优先，确定性后端兜底（交付物第 2 项）。

两个后端实现同一个 Embedder 协议，切换只靠环境变量 EMBED_BACKEND：

  EMBED_BACKEND=local          读 EMBED_BASE_URL / EMBED_MODEL，走 OpenAI 兼容 /embeddings
  EMBED_BACKEND=deterministic  TF-IDF 字符 2-4 gram + TruncatedSVD(64, random_state=42)

deterministic 不联网、无随机性，CI 与买家机器上都能跑出同一组数字。
本地嵌入模型地址只从环境变量读取，代码里没有任何境外接口。
"""
from __future__ import annotations

import json
import math
import os
import urllib.request
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    name: str

    def fit(self, corpus: Sequence[str]) -> "Embedder":  # pragma: no cover - 协议声明
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        ...


def _l2(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return mat / norm


class DeterministicEmbedder:
    """字符 n-gram TF-IDF + SVD。固定随机种子，跨机器结果一致。"""

    name = "deterministic"

    def __init__(self, n_components: int = 64, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self._vec = None
        self._svd = None

    def fit(self, corpus: Sequence[str]) -> "DeterministicEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            min_df=1,
            sublinear_tf=True,
        )
        mat = self._vec.fit_transform(list(corpus))
        comps = max(2, min(self.n_components, mat.shape[1] - 1, mat.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=comps, random_state=self.random_state)
        self._svd.fit(mat)
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._vec is None or self._svd is None:
            raise RuntimeError("先 fit(corpus) 再 encode")
        mat = self._vec.transform(list(texts))
        return _l2(self._svd.transform(mat).astype(np.float64))


class LocalEmbedder:
    """OpenAI 兼容 /embeddings。地址与模型名只从环境变量读。"""

    name = "local"

    def __init__(self, timeout: float = 30.0, retries: int = 2) -> None:
        base = os.environ.get("EMBED_BASE_URL", "").rstrip("/")
        if not base:
            raise RuntimeError("EMBED_BACKEND=local 时必须设置 EMBED_BASE_URL")
        if "://" in base and not base.startswith(("http://127.0.0.1", "http://localhost", "http://10.", "http://192.168.")):
            raise RuntimeError("EMBED_BASE_URL 指向非内网地址，本项目禁止境外接口")
        self.url = base + "/embeddings"
        self.model = os.environ.get("EMBED_MODEL", "bge-m3")
        self.token = os.environ.get("EMBED_TOKEN", "")
        self.timeout = timeout
        self.retries = retries

    def fit(self, corpus: Sequence[str]) -> "LocalEmbedder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                headers = {"Content-Type": "application/json"}
                if self.token:
                    headers["Authorization"] = "Bearer " + self.token
                req = urllib.request.Request(self.url, data=payload, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                vecs = [row["embedding"] for row in body["data"]]
                return _l2(np.asarray(vecs, dtype=np.float64))
            except Exception as exc:  # 网络或体格式问题，重试后抛出
                last = exc
        raise RuntimeError("本地嵌入调用失败：%s" % last)


def get_embedder(backend: str | None = None) -> Embedder:
    backend = (backend or os.environ.get("EMBED_BACKEND") or "deterministic").lower()
    if backend == "local":
        return LocalEmbedder()
    if backend == "deterministic":
        return DeterministicEmbedder()
    raise ValueError("未知 EMBED_BACKEND：%s" % backend)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """两个已归一化向量的余弦相似度。"""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    value = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, value))


def pairwise_cosine_ok(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
    if not math.isfinite(threshold):
        return False
    return cosine(a, b) >= threshold
