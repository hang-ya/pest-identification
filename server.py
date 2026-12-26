# -*- coding: utf-8 -*-
"""
本地服务：托管网页 App + 代理通义千问（Qwen）大模型 API
运行：python server.py  然后浏览器打开 http://localhost:8000

为什么要有这个后端：
1. 浏览器直接调通义千问 API 有跨域限制；
2. API Key 不能暴露在前端网页里，放后端才安全。
"""
import os
import json
import http.server
import urllib.request

PORT = 8000
API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")   # 通义千问密钥：优先读环境变量，或由网页里用户自行填写
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
TEXT_MODEL = "qwen3.8-max"     # 文字模型（生成详细防治方案）
VL_MODEL = "qwen3.8-flash"     # 视觉模型（看图交叉验证）

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=APP_DIR, **kwargs)

    def do_POST(self):
        if self.path != "/api/qwen":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            model = body.get("model", TEXT_MODEL)
            messages = body.get("messages", [])
            api_key = body.get("api_key") or API_KEY   # 用户自定义优先
            base_url = BASE_URL  # 固定上游地址，忽略请求体传入的 base_url
            payload = json.dumps({"model": model, "messages": messages}).encode("utf-8")
            req = urllib.request.Request(
                base_url + "/chat/completions",
                data=payload,
                headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            content = data["choices"][0]["message"]["content"]
            self._json({"ok": True, "content": content})
        except Exception as e:
            self._json({"ok": False, "error": str(e)})

    def _json(self, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass  # 关闭访问日志


if __name__ == "__main__":
    print(f"服务已启动: http://localhost:{PORT}")
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
