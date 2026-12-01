"""本地嵌入服务：把确定性向量化器包装成 HTTP 服务，只监听 127.0.0.1。

存在的意义：生产路径要求「本地部署的嵌入模型」，并且不允许境外接口。
本服务随仓库交付，用标准库 http.server 起一个 OpenAI 兼容的 /embeddings 端点，
由同一台机器上的 `failures/embed.py::LocalEmbedder` 调用——整条链路都在内网，
不需要联网、不需要任何模型权重下载。

    python scripts/serve_local_embedding.py --data data/dev_failures.jsonl --port 8123

启动后：
    EMBED_BACKEND=local EMBED_BASE_URL=http://127.0.0.1:8123 python -m failures.cli ...

接客户自建的神经网络嵌入服务（如 Xinference / TEI）时，把 EMBED_BASE_URL 指过去即可，
本模块与 failures/ 下的代码都不需要改。
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from failures.embed import DeterministicEmbedder  # noqa: E402
from failures.loader import describe_all, load_cases  # noqa: E402


class _Handler(BaseHTTPRequestHandler):
    model: DeterministicEmbedder | None = None
    token: str = ""

    def log_message(self, fmt, *args):  # 安静：不要每个请求刷一行
        pass

    def _authorised(self) -> bool:
        """设置了 token 就必须带 Authorization: Bearer <token>，避免同机其他进程直接取数据。"""
        if not self.token:
            return True
        return self.headers.get("Authorization", "") == "Bearer " + self.token

    def do_GET(self):
        if not self._authorised():
            self._json(401, {"error": "unauthorized"})
            return
        if self.path == "/health":
            self._json(200, {"status": "ok", "model": "tfidf-svd-local"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorised():
            self._json(401, {"error": "unauthorized"})
            return
        if self.path != "/embeddings":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            texts = body["input"]
            if isinstance(texts, str):
                texts = [texts]
        except Exception as exc:
            self._json(400, {"error": "bad request: %s" % exc})
            return
        if self.model is None:
            self._json(503, {"error": "model not ready"})
            return
        vectors = self.model.encode(texts)
        self._json(200, {
            "object": "list",
            "model": body.get("model", "tfidf-svd-local"),
            "data": [
                {"object": "embedding", "index": i, "embedding": [round(float(x), 8) for x in row]}
                for i, row in enumerate(vectors)
            ],
        })

    def _json(self, code: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def build_model(data_path: str | Path) -> DeterministicEmbedder:
    cases = load_cases(data_path)
    return DeterministicEmbedder().fit(describe_all(cases))


def serve(model: DeterministicEmbedder, host: str = "127.0.0.1", port: int = 8123,
          background: bool = False, token: str = "") -> ThreadingHTTPServer:
    handler = type("BoundHandler", (_Handler,), {"model": model, "token": token})
    server = ThreadingHTTPServer((host, port), handler)
    if background:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "dev_failures.jsonl"))
    ap.add_argument("--host", default="127.0.0.1", help="只允许回环或内网地址")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--token", default="", help="设置后客户端必须带 Authorization: Bearer <token>")
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost") and not args.host.startswith(("10.", "192.168.")):
        print("拒绝监听非内网地址：%s" % args.host, file=sys.stderr)
        return 2
    model = build_model(args.data)
    server = serve(model, args.host, args.port, token=args.token)
    print("本地嵌入服务已启动：http://%s:%d  (POST /embeddings, GET /health)" % (args.host, args.port))
    print("鉴权：%s" % ("已启用 token" if args.token else "未设 token（仅建议在单用户机器上使用）"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
