"""Advanced Reasoning offer: timers, the 30s wait, late taps and who may tap."""

import asyncio
import importlib.util
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3] / "plugins" / "norg-advanced-routing"
FABLE = "anthropic/claude-fable-5.2"


@pytest.fixture
def plugin(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "norg_adv", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["norg_adv"] = module
    spec.loader.exec_module(module)
    now = [1000.0]
    module.offers = module.Offers(clock=lambda: now[0])
    module.now = now
    module.sent = []
    module._telegram.update(loop=object())
    monkeypatch.setattr(module, "_send", lambda *a, **k: module.sent.append((a, k)))
    monkeypatch.setattr(module, "_on_loop", lambda _: None)
    monkeypatch.setattr(module, "WAIT_SECS", 0.01)
    monkeypatch.setattr(module.manifest, "preview", lambda request, recent: (
        module.tier, FABLE if module.tier == "advanced_reasoning" else
        "~anthropic/claude-sonnet-latest" if module.tier == "complex" else "~anthropic/claude-opus-latest"))
    monkeypatch.setattr("gateway.session_context.get_session_env",
                        lambda name, default="": "42" if name.endswith("CHAT_ID") else default)
    module.tier = "reasoning"
    return module


def call(plugin, **context):
    context = {"provider": "manifest", "platform": "telegram", "turn_id": "t1", **context}
    result = plugin.route({"tools": [{}], "messages": []}, **context)
    return result and result["request"]["extra_headers"]


def only_prompt(plugin):
    (prompt,) = plugin.offers.prompts.values()
    return prompt


def test_no_reply_means_the_predicted_tier_and_no_second_prompt(plugin):
    assert call(plugin) == {"x-norg-tier": "reasoning"}
    plugin.now[0] += 14 * 60
    assert call(plugin) is None
    assert len(plugin.sent) == 1


def test_prompts_again_after_fifteen_minutes(plugin):
    call(plugin)
    plugin.now[0] += 15 * 60
    call(plugin)
    assert len(plugin.sent) == 2


def test_choice_during_the_wait_applies_at_once_then_expires(plugin, monkeypatch):
    monkeypatch.setattr(plugin, "WAIT_SECS", 5)
    tap_once = iter([threading.Timer(0.02, lambda: plugin.offers.choose(only_prompt(plugin), FABLE))])
    monkeypatch.setattr(plugin, "_on_loop", lambda _: [timer.start() for timer in tap_once])
    assert call(plugin) == {"x-norg-tier": "advanced_reasoning", "x-norg-model": FABLE}
    plugin.tier = "standard"
    assert call(plugin) is None
    plugin.tier, plugin.now[0] = "complex", plugin.now[0] + 15 * 60
    monkeypatch.setattr(plugin, "WAIT_SECS", 0.01)
    monkeypatch.setattr(plugin, "_on_loop", lambda _: None)
    assert call(plugin) == {"x-norg-tier": "complex"}


@pytest.mark.parametrize("context", [{"platform": "cron"}, {"platform": "subagent"}, {"provider": "other"}])
def test_background_work_is_never_prompted(plugin, context):
    assert call(plugin, **context) is None
    assert plugin.sent == []


@pytest.mark.parametrize("tier", ["simple", "standard"])
def test_other_tiers_are_left_alone(plugin, tier):
    plugin.tier = tier
    assert call(plugin) is None
    assert plugin.sent == []


def test_a_specialist_topic_is_announced_once_per_turn(plugin):
    plugin.tier = "advanced_reasoning"
    assert call(plugin) is None
    assert call(plugin) is None
    call(plugin, turn_id="t2")
    texts = [args[2] for args, _ in plugin.sent]
    assert texts == ["Advanced Reasoning model - Fable 5.2 used."] * 2
    assert plugin.offers.may_prompt()


def test_each_opted_in_question_reports_the_time_left(plugin):
    call(plugin)
    plugin.offers.choose(only_prompt(plugin), FABLE)
    plugin.sent.clear()
    call(plugin, turn_id="t2")
    call(plugin, turn_id="t2")
    plugin.now[0] += 150
    plugin.tier = "complex"
    call(plugin, turn_id="t3")
    assert [args[2] for args, _ in plugin.sent] == [
        "Advanced Reasoning model - Fable 5.2 used. 15:00 left until reverting to Opus.",
        "Advanced Reasoning model - Fable 5.2 used. 12:30 left until reverting to Sonnet.",
    ]


def test_a_router_failure_means_normal_routing(plugin, monkeypatch):
    monkeypatch.setattr(plugin.manifest, "preview", lambda *a: 1 / 0)
    assert call(plugin) is None


class Query:
    def __init__(self, data, user=1):
        self.data, self.from_user, self.toasts, self.replies = data, SimpleNamespace(id=user), [], []
        self.message = SimpleNamespace(chat=SimpleNamespace(id=42, type="private"), reply_text=self._reply)

    async def answer(self, text=None):
        self.toasts.append(text)

    async def _reply(self, text):
        self.replies.append(text)


def tap(plugin, monkeypatch, query):
    async def ready(_):
        return True

    monkeypatch.setattr("plugins.platforms.telegram.telegram_live_gates.authorization_ready", ready)
    plugin._telegram["adapter"] = SimpleNamespace(_is_callback_user_authorized=lambda user, **_: user == "1")
    asyncio.run(plugin.on_tap(SimpleNamespace(callback_query=query), None))


def test_late_tap_upgrades_once_and_opens_the_window(plugin, monkeypatch):
    call(plugin)
    plugin.remember(turn_id="t1", conversation_history=[{"role": "user", "content": "q"}])
    started = []
    monkeypatch.setattr(plugin, "threading", SimpleNamespace(
        Thread=lambda target, args, daemon: SimpleNamespace(start=lambda: started.append(args))))
    query = Query(f"norgadv:{only_prompt(plugin).id}:fable")
    tap(plugin, monkeypatch, query)
    tap(plugin, monkeypatch, query)
    assert len(started) == 1 and started[0][2] == FABLE
    assert plugin.offers.active_model() == FABLE


def test_a_stranger_cannot_tap(plugin, monkeypatch):
    call(plugin)
    query = Query(f"norgadv:{only_prompt(plugin).id}:fable", user=999)
    tap(plugin, monkeypatch, query)
    assert plugin.offers.active_model() is None


def test_unknown_offer_is_expired(plugin, monkeypatch):
    query = Query("norgadv:gone:fable")
    tap(plugin, monkeypatch, query)
    assert query.toasts == ["This offer has expired."]


def test_upgrade_history_carries_no_tool_structure(plugin):
    history = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "send it"},
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "mail", "arguments": "{}"}}]},
        {"role": "tool", "content": "sent"},
        {"role": "assistant", "content": "Done."},
    ]
    plain = plugin.manifest.plain_history(history)
    assert [m["role"] for m in plain] == ["user", "assistant", "user", "assistant"]
    assert all(set(m) == {"role", "content"} for m in plain)
    assert "[ran mail {}]" in plain[1]["content"]
