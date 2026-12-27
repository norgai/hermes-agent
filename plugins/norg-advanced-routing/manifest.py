"""Calls to the local Manifest router: predict a tier, and re-answer without tools."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

_PREVIEW_LIMIT = 900_000  # Manifest rejects bodies over 1 MB
_UPGRADE_LIMIT = 600_000
_UPGRADE_SYSTEM = (
    "You are giving a stronger second answer to the last request in this conversation. You have no "
    "tools: do not claim to have taken any action, and do not ask to take one. Actions recorded in "
    "the conversation have already happened."
)
_UPGRADE_ASK = "Give your improved answer to my last request now."


def _base() -> str:
    return os.environ.get("MANIFEST_BASE_URL", "http://127.0.0.1:2099/v1").rstrip("/")


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    key = os.environ.get("MANIFEST_API_KEY", "")
    request = urllib.request.Request(
        url, json.dumps(body).encode(),
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def preview(request: dict, recent_tiers: list[str]) -> tuple[str, str]:
    """Ask Manifest which tier and model this request would get."""
    messages = [{"role": m.get("role"), "content": _text(m.get("content"))} for m in request.get("messages", [])]
    while sum(len(m["content"]) for m in messages) > _PREVIEW_LIMIT:
        longest = max(messages, key=lambda m: len(m["content"]))
        longest["content"] = longest["content"][: len(longest["content"]) // 2]
    body: dict[str, Any] = {"messages": messages}
    for key in ("tools", "tool_choice", "max_tokens"):
        if request.get(key) is not None:
            body[key] = request[key]
    if recent_tiers:
        body["recentTiers"] = recent_tiers
    root = _base().removesuffix("/v1")
    decision = _post(f"{root}/api/v1/routing/resolve", body, {}, 10)
    return decision["tier"], decision.get("model") or ""


def plain_history(history: list) -> list[dict]:
    """The conversation as plain user/assistant text, newest kept when it is too long.

    Tool calls and results become text, because no tools are offered on the re-answer.
    """
    out: list[dict] = []
    for message in history:
        role, text = message.get("role"), _text(message.get("content"))
        if role == "tool":
            role, text = "user", f"[tool result] {text[:4000]}"
        calls = [c.get("function", {}) for c in message.get("tool_calls") or []]
        text = "\n".join([text, *(f"[ran {c.get('name')} {str(c.get('arguments'))[:500]}]" for c in calls)]).strip()
        if role in ("user", "assistant") and text:
            out.append({"role": role, "content": text})
    while len(out) > 1 and sum(len(m["content"]) for m in out) > _UPGRADE_LIMIT:
        out.pop(0)
    return out


def upgrade(history: list, model: str) -> str:
    """Re-answer a finished conversation on the advanced model, with no tools."""
    messages = [{"role": "system", "content": _UPGRADE_SYSTEM}, *plain_history(history),
                {"role": "user", "content": _UPGRADE_ASK}]
    reply = _post(
        f"{_base()}/chat/completions", {"model": "auto", "messages": messages, "stream": False},
        {"x-norg-tier": "advanced_reasoning", "x-norg-model": model}, 600)
    return _text(reply["choices"][0]["message"].get("content")) or "(the model returned no text)"
