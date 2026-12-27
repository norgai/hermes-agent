"""Offer Manifest's Advanced Reasoning tier from Telegram.

Before a call that would use Complex or Reasoning, ask (at most once per 15 minutes) whether to
use a stronger model, waiting 30s. A later tap re-answers that request without tools.
Every failure means normal routing.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from typing import Any, Optional

from . import manifest
from .state import KEEP, Offers, Prompt

logger = logging.getLogger(__name__)

WAIT_SECS = 30
PATTERN = "^norgadv:"
ADVANCED = "advanced_reasoning"
OFFERED_TIERS = ("complex", "reasoning")
DEFAULT_MODELS = {
    "fable": ("Fable 5.2 (default)", "anthropic/claude-fable-5.2"),
    "astra": ("GPT-6.3 Astra", "openai/gpt-6.3-astra"),
}

offers = Offers()
_recent: deque = deque(maxlen=5)
_telegram: dict[str, Any] = {}
_noticed: deque = deque(maxlen=50)  # turns already told about an automatic Advanced call


def models() -> dict[str, tuple[str, str]]:
    """Button choices: ``norg_advanced_routing.models`` in config.yaml, else the defaults."""
    try:
        from hermes_cli.config import load_config_readonly
        configured = (load_config_readonly().get("norg_advanced_routing") or {}).get("models")
        if configured:
            return {m["key"]: (m["label"], m["id"]) for m in configured}
    except Exception:
        logger.warning("norg-advanced-routing: bad model list, using defaults", exc_info=True)
    return DEFAULT_MODELS


def _on_loop(coroutine, timeout: float = 15):
    return asyncio.run_coroutine_threadsafe(coroutine, _telegram["loop"]).result(timeout)


async def _send(chat_id: str, thread_id: Optional[str], text: str, buttons: bool = False,
                prompt_id: str = "") -> None:
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    markup = None
    if buttons:
        choices = [(label, key) for key, (label, _) in models().items()] + [("Keep normal", KEEP)]
        markup = InlineKeyboardMarkup(
            [[InlineKeyboardButton(label, callback_data=f"norgadv:{prompt_id}:{key}")] for label, key in choices])
    await _telegram["app"].bot.send_message(
        chat_id=int(chat_id), text=text, reply_markup=markup,
        message_thread_id=int(thread_id) if thread_id else None)


def _ask(chat_id: str, thread_id: Optional[str], turn_id: str, tier: str) -> None:
    """Show the offer and wait up to WAIT_SECS for a tap."""
    prompt = offers.open(chat_id, thread_id, turn_id)
    if prompt is None:
        return
    text = (f"This looks like {tier} work. Use Advanced Reasoning for the next 15 minutes?\n"
            f"No reply in {WAIT_SECS}s: normal routing. You can still tap later to upgrade the answer.")
    try:
        _on_loop(_send(chat_id, thread_id, text, buttons=True, prompt_id=prompt.id))
        prompt.answered.wait(WAIT_SECS)
    finally:
        prompt.waiting = False


def _time_left() -> str:
    minutes, seconds = divmod(int(offers.seconds_left()), 60)
    return f"{minutes}:{seconds:02d} left"


def _family(model: str) -> str:
    """The short name of a routed model: Opus or Sonnet, else its id."""
    return next((name for name in ("Opus", "Sonnet", "Haiku") if name.lower() in model), model)


def _notice(chat_id: str, thread_id: Optional[str], turn_id: str, model: str, extra: str = "") -> None:
    """Say once per turn that the Advanced model is answering."""
    if turn_id in _noticed:
        return
    _noticed.append(turn_id)
    name = next((label for label, known in models().values() if known == model), model)
    text = f"Advanced Reasoning model - {name.removesuffix(' (default)')} used.{extra}"
    try:
        _on_loop(_send(chat_id, thread_id, text))
    except Exception:  # a lost notice must not change the routing
        logger.warning("norg-advanced-routing: notice not sent", exc_info=True)


def _headers(request: dict, tier: str, model: Optional[str] = None) -> dict:
    headers = {**(request.get("extra_headers") or {}), "x-norg-tier": tier}
    if model:
        headers["x-norg-model"] = model
    return {"request": {**request, "extra_headers": headers}}


def route(request: dict, **context: Any) -> Optional[dict]:
    """``llm_request`` middleware: pin the tier, offering the advanced one when it is due."""
    if context.get("provider") != "manifest" or context.get("platform") != "telegram":
        return None
    if not request.get("tools") or "loop" not in _telegram:
        return None
    try:
        return _route(request, str(context.get("turn_id") or ""))
    except Exception:
        logger.warning("norg-advanced-routing: using normal routing", exc_info=True)
        return None


def _route(request: dict, turn_id: str) -> Optional[dict]:
    from gateway.session_context import get_session_env

    chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
    if not chat_id:
        return None
    thread_id = get_session_env("HERMES_SESSION_THREAD_ID", "") or None
    tier, chosen = manifest.preview(request, list(_recent))
    _recent.appendleft(tier)
    if tier == ADVANCED:  # a specialist topic: Manifest routes it there without being asked
        _notice(chat_id, thread_id, turn_id, chosen)
        return None
    if tier not in OFFERED_TIERS or (offers.active_model() is None and not offers.may_prompt()):
        return None
    if offers.active_model() is None:
        _ask(chat_id, thread_id, turn_id, tier)
    model = offers.active_model()
    if not model:
        return _headers(request, tier)
    _notice(chat_id, thread_id, turn_id, model, f" {_time_left()} until reverting to {_family(chosen)}.")
    return _headers(request, ADVANCED, model)


def remember(turn_id: str = "", conversation_history: Optional[list] = None, **_: Any) -> None:
    """``post_llm_call`` hook: keep the finished turn for a late upgrade."""
    if turn_id and conversation_history:
        offers.finish_turn(str(turn_id), conversation_history)


def _upgrade(prompt: Prompt, label: str, model: str) -> None:
    """Re-answer on a worker thread and post the result."""
    try:
        answer = manifest.upgrade(prompt.history, model)
        text = f"Upgraded answer ({label}):\n\n{answer}"
    except Exception:
        logger.warning("norg-advanced-routing: upgrade failed", exc_info=True)
        text = "The upgraded answer failed. Tap the button again to retry."
    try:
        for start in range(0, len(text), 4000):
            _on_loop(_send(prompt.chat_id, prompt.thread_id, text[start:start + 4000]))
    finally:
        prompt.upgrading = False


async def on_tap(update: Any, context: Any) -> None:
    """A button press: open the window, and upgrade the answer if the wait already ended."""
    from plugins.platforms.telegram.telegram_live_gates import authorization_ready

    query, adapter = update.callback_query, _telegram["adapter"]
    _, prompt_id, key = query.data.split(":", 2)
    prompt = offers.prompts.get(prompt_id)
    chat = query.message.chat if query.message else None
    allowed = chat is not None and await authorization_ready(adapter) and adapter._is_callback_user_authorized(
        str(query.from_user.id), chat_id=str(chat.id), chat_type=str(chat.type))
    if not allowed:
        await query.answer("You are not allowed to use this.")
        return
    if prompt is None or str(chat.id) != prompt.chat_id:
        await query.answer("This offer has expired.")
        return
    if key == KEEP:
        offers.choose(prompt, KEEP)
        await query.answer("Keeping normal routing.")
        return
    choice = models().get(key)
    if choice is None:
        await query.answer("That model is no longer offered.")
        return
    label, model = choice
    offers.choose(prompt, model)
    await query.answer(f"{label}: {_time_left()}.")
    if not prompt.waiting and prompt.history and not prompt.upgrading:
        prompt.upgrading = True
        await query.message.reply_text(f"Working on an upgraded answer with {label}… {_time_left()} on Advanced.")
        threading.Thread(target=_upgrade, args=(prompt, label, model), daemon=True).start()


def wire_telegram(app: Any, adapter: Any) -> None:
    """Called by the Telegram adapter at connect, on its event loop."""
    from telegram.ext import CallbackQueryHandler

    _telegram.update(app=app, adapter=adapter, loop=asyncio.get_event_loop())
    app.add_handler(CallbackQueryHandler(on_tap, pattern=PATTERN))


def register(ctx: Any) -> None:
    ctx.register_middleware("llm_request", route)
    ctx.register_hook("post_llm_call", remember)
    ctx.register_telegram_handler(wire_telegram)
