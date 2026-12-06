"""Minimal stateless MCP client (Streamable HTTP, raw JSON-RPC tools/call).

Per the platform docs the server is stateless and accepts tools/call without a
handshake. Seat access_token is only ever sent to the grant's gameapi_server_url.
"""
import json
import urllib.error
import urllib.request


class McpError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:200]}")
        self.status, self.body = status, body


class McpClient:
    def __init__(self, server_url, token, timeout=60):
        base = server_url.rstrip("/")
        self.url = base if base.endswith("/mcp") else base + "/mcp"
        self.token, self.timeout, self._id = token, timeout, 0

    def call_tool(self, name, args=None):
        self._id += 1
        payload = {"jsonrpc": "2.0", "id": self._id, "method": "tools/call",
                   "params": {"name": name, "arguments": args or {}}}
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream",
                     "Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body, ctype = r.read().decode(), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            raise McpError(e.code, e.read().decode(errors="replace"))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise McpError(0, str(e))
        if "event-stream" in ctype:
            datas = [l[5:].strip() for l in body.splitlines() if l.startswith("data:")]
            body = datas[-1] if datas else "{}"
        msg = json.loads(body)
        if "error" in msg:
            return {"error": "RPC_ERROR", "detail": json.dumps(msg["error"])}
        res = msg.get("result", {})
        if res.get("structuredContent") is not None:
            return res["structuredContent"]
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        try:
            return json.loads(text)
        except ValueError:
            return {"error": "BAD_RESPONSE", "detail": text[:200]}
