"""Tiny OpenAI-compatible chat client (Ollama / LM Studio / llama.cpp / vLLM ...). Stdlib only."""
import json
import os
import re
import threading
import urllib.request

# Extra tokens granted when a reasoning model is allowed to think (thinking counts against max_tokens).
# Seats of one process share one local model: cap in-flight requests so queueing doesn't eat request timeouts.
# Default 1 = one slot (check `total_slots` in GET /props of llama-server; raise it together with `-np N`).
_SLOTS = threading.BoundedSemaphore(int(os.environ.get("LLM_CONCURRENCY", "1")))
THINK_BUDGET = int(os.environ.get("LLM_THINK_BUDGET", "1500"))


class LlmBusy(Exception):
    pass


class _Slot:
    """Wait for a free model slot (max timeout/2 s), so queueing doesn't count against the request timeout."""

    def __init__(self, timeout):
        self.wait = max(1.0, timeout / 2)

    def __enter__(self):
        if not _SLOTS.acquire(timeout=self.wait):
            raise LlmBusy(f"model busy, no free slot within {self.wait:.0f}s")

    def __exit__(self, *a):
        _SLOTS.release()


class OpenAIClient:
    def __init__(self, base_url=None, model=None, api_key=None):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "qwen2.5:7b-instruct")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "local")

    def chat(self, system, user, timeout=30, max_tokens=400, temperature=0.7, think=False):
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens + (THINK_BUDGET if think else 0),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if not think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with _Slot(timeout), urllib.request.urlopen(req, timeout=timeout) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class ClaudeCodeClient:
    """Calls the local Claude Code CLI in headless mode (`claude -p`).

    Claude Code honours ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL, so pointing those at a
    local Anthropic-compatible gateway makes this drive a local LLM. Tools, MCP, skills and session
    persistence are all disabled: it acts as a plain text completion, and it runs in a scratch directory so
    no project CLAUDE.md or files are visible to it.
    """

    def __init__(self, model=None, binary=None):
        import shutil
        self.bin = binary or os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"
        self.model = model or os.environ.get("CLAUDE_CODE_MODEL")  # None -> Claude Code's default
        self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "(default)")

    def chat(self, system, user, timeout=30, max_tokens=None, temperature=None, think=False):
        import subprocess, tempfile
        cmd = [self.bin, "-p", "--system-prompt", system, "--tools", "", "--no-session-persistence",
               "--disable-slash-commands", "--strict-mcp-config", "--output-format", "text"]
        if self.model:
            cmd += ["--model", self.model]
        with tempfile.TemporaryDirectory() as cwd:
            r = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                               timeout=timeout, cwd=cwd)
        if r.returncode != 0:
            raise RuntimeError(f"claude exited {r.returncode}: {(r.stderr or r.stdout)[:200]}")
        return re.sub(r"<think>.*?</think>", "", r.stdout, flags=re.S).strip()


class AnthropicClient:
    """Anthropic Messages API client, same wire format and env vars Claude Code uses.

    POST {ANTHROPIC_BASE_URL}/v1/messages  with  {model, max_tokens, system, messages:[{role, content}]}
    Auth: ANTHROPIC_AUTH_TOKEN -> `Authorization: Bearer`, ANTHROPIC_API_KEY -> `x-api-key`.
    Set ANTHROPIC_BASE_URL to a local Anthropic-compatible gateway (LiteLLM, claude-code-router, Ollama's
    /v1/messages, vLLM ...) and ANTHROPIC_MODEL to the local model name.
    """

    def __init__(self, base_url=None, model=None):
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-5-5"
        self.token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
        self.key = os.environ.get("ANTHROPIC_API_KEY")

    def chat(self, system, user, timeout=30, max_tokens=400, temperature=0.7, think=False):
        url = self.base_url + ("/messages" if self.base_url.endswith("/v1") else "/v1/messages")
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        if self.key:
            headers["x-api-key"] = self.key
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body = {"model": self.model, "max_tokens": max_tokens + (THINK_BUDGET if think else 0),
                "temperature": temperature, "system": system, "messages": [{"role": "user", "content": user}]}
        if not think:
            body["thinking"] = {"type": "disabled"}  # servers that don't think ignore this
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with _Slot(timeout), urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def make_client(backend=None):
    backend = (backend or os.environ.get("LLM_BACKEND", "anthropic")).lower()
    return {"openai": OpenAIClient, "claude-code": ClaudeCodeClient}.get(backend, AnthropicClient)()


LlmClient = OpenAIClient
