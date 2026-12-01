"""验收第 1 条的本地服务路径：走 HTTP 的 local 后端，ARI 同样 ≥ 0.7。

这条测试把「本地部署的嵌入模型」落到可验证的代码上：
在 127.0.0.1 上起一个真实的 HTTP 服务（scripts/serve_local_embedding.py），
让 LocalEmbedder 通过 /embeddings 取向量，再跑聚类与 ARI。
整条链路不联网、不依赖外部 API，证明 local 后端不是摆设。
"""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from failures.cluster import cluster
from failures.embed import LocalEmbedder
from failures.evaluate import adjusted_rand
from failures.loader import describe_all, labels_of, load_cases

import serve_local_embedding as sle

DEV = ROOT / "data" / "dev_failures.jsonl"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def local_service():
    model = sle.build_model(DEV)
    port = free_port()
    server = sle.serve(model, "127.0.0.1", port, background=True)
    yield "http://127.0.0.1:%d" % port
    server.shutdown()
    server.server_close()


def test_local_backend_reaches_ari_bar(local_service, monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "local")
    monkeypatch.setenv("EMBED_BASE_URL", local_service)
    monkeypatch.setenv("EMBED_MODEL", "tfidf-svd-local")

    cases = load_cases(DEV)
    texts = describe_all(cases)
    embedder = LocalEmbedder()
    assert embedder.name == "local"
    vectors = embedder.encode(texts)
    assert vectors.shape[0] == len(cases)

    result = cluster(vectors, min_cluster_size=5)
    ari = adjusted_rand(labels_of(cases), result.labels)
    print("\n[local backend] adjusted_rand_score = %.4f (clusters=%d, noise=%d) via %s"
          % (ari, len(result.clusters), len(result.noise_indices()), local_service))
    assert ari >= 0.70


def test_local_backend_rejects_public_host(monkeypatch):
    monkeypatch.setenv("EMBED_BASE_URL", "https://api.example.com/v1")
    with pytest.raises(RuntimeError):
        LocalEmbedder()


def test_token_protects_local_service(monkeypatch):
    """设了 token 的本地服务：不带 token 的请求应被拒，带对了才通。"""
    import json
    import urllib.error
    import urllib.request

    model = sle.build_model(DEV)
    port = free_port()
    server = sle.serve(model, "127.0.0.1", port, background=True, token="s3cret")
    url = "http://127.0.0.1:%d/embeddings" % port
    body = json.dumps({"input": ["hello"]}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=10)
        assert err.value.code == 401

        monkeypatch.setenv("EMBED_BASE_URL", "http://127.0.0.1:%d" % port)
        monkeypatch.setenv("EMBED_TOKEN", "s3cret")
        vectors = LocalEmbedder().encode(["hello"])
        assert vectors.shape[0] == 1
    finally:
        server.shutdown()
        server.server_close()
