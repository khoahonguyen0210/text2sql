import json

import httpx


class ChatClient:
    def __init__(self, base_url: str, timeout_s: float = 120.0):
        self.http = httpx.Client(base_url=base_url, timeout=timeout_s)

    def _message(self, model: str, messages: list[dict], max_tokens: int, **options) -> dict:
        reply = self.http.post("/chat/completions", json={
            "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            **options})
        reply.raise_for_status()
        return reply.json()["choices"][0]["message"]

    def text(self, model: str, messages: list[dict], max_tokens: int = 256,
             temperature: float = 0.0) -> str:
        return self._message(model, messages, max_tokens, temperature=temperature,
                             seed=0)["content"] or ""

    def tool_call(self, model: str, messages: list[dict], tools: list[dict],
                  max_tokens: int = 256) -> tuple[str, dict]:
        message = self._message(model, messages, max_tokens, tools=tools, tool_choice="required")
        calls = message.get("tool_calls") or []
        if not calls:
            return "", {}
        call = calls[0]["function"]
        try:
            arguments = json.loads(call["arguments"])
        except json.JSONDecodeError:
            arguments = {}
        return call["name"], arguments if isinstance(arguments, dict) else {}
