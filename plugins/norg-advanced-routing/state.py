"""Timers and prompts for the Advanced Reasoning offer. Pure logic: no I/O, injectable clock."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

WINDOW_SECS = 15 * 60
PROMPT_EVERY_SECS = 15 * 60
KEEP_PROMPTS_SECS = 24 * 60 * 60
KEEP = "keep"


@dataclass
class Prompt:
    """One offer shown to the user, with what is needed to upgrade its answer later."""

    id: str
    chat_id: str
    thread_id: Optional[str]
    turn_id: str
    created: float
    answered: threading.Event = field(default_factory=threading.Event)
    waiting: bool = True
    history: Optional[list] = None
    upgrading: bool = False


class Offers:
    """When to offer, which model is active, and the offers still open to a late click."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._last_prompt: Optional[float] = None
        self._until = 0.0
        self._model: Optional[str] = None
        self.prompts: dict[str, Prompt] = {}

    def active_model(self) -> Optional[str]:
        """The opted-in model while its window is open, else None."""
        with self._lock:
            return self._model if self._clock() < self._until else None

    def seconds_left(self) -> float:
        with self._lock:
            return max(0.0, self._until - self._clock())

    def may_prompt(self) -> bool:
        with self._lock:
            return self._may_prompt()

    def _may_prompt(self) -> bool:
        now = self._clock()
        recent = self._last_prompt is not None and now - self._last_prompt < PROMPT_EVERY_SECS
        return now >= self._until and not recent

    def open(self, chat_id: str, thread_id: Optional[str], turn_id: str) -> Optional[Prompt]:
        """Start an offer, or None when one is not due (checked and claimed atomically)."""
        with self._lock:
            if not self._may_prompt():
                return None
            now = self._clock()
            self._last_prompt = now
            self.prompts = {k: p for k, p in self.prompts.items() if now - p.created < KEEP_PROMPTS_SECS}
            prompt = Prompt(uuid.uuid4().hex[:12], chat_id, thread_id, turn_id, now)
            self.prompts[prompt.id] = prompt
            return prompt

    def choose(self, prompt: Prompt, model: str) -> None:
        """Record a button press: a model opens a fresh window, KEEP changes nothing."""
        if model != KEEP:
            with self._lock:
                self._model, self._until = model, self._clock() + WINDOW_SECS
        prompt.answered.set()

    def finish_turn(self, turn_id: str, history: list) -> None:
        """Keep the finished conversation so a late click can re-answer it."""
        with self._lock:
            for prompt in self.prompts.values():
                if prompt.turn_id == turn_id:
                    prompt.history = history
