from __future__ import annotations
from typing import List, Iterable, Optional
import os
import threading

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage


DEFAULT_SYSTEM_TEXT = (
    'Act as a chatbot for ABC Electronics.\n'
    '1) Address as Sir/Ma\'am based on name.\n'
    '2) Keep it to 2 lines: "Hello Sir/Ma\'am, welcome to ABC Electronics. How may I help you?" '
)


class ABCChatbot:
    """
    A small wrapper around ChatGoogleGenerativeAI that maintains conversation history.
    Designed for LangChain 1.x.

    Typical usage:
        bot = ABCChatbot()
        reply = bot.respond("Hi, I'm Alex.")
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-pro",
        temperature: float = 0.0,
        system_text: str = DEFAULT_SYSTEM_TEXT,
        start_history: Optional[List[BaseMessage]] = None,
    ) -> None:
        """
        :param api_key: Google API key. If None, reads GOOGLE_API_KEY from env.
        :param model: Model name.
        :param temperature: Sampling temperature.
        :param system_text: Initial system prompt to seed history.
        :param start_history: Optional preloaded history (must include a SystemMessage if provided).
        """
        api_key = "AIzaSyC7mvv7UlvBitUAsXf6_wDJ6aVhHFQGJ6M"
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Pass api_key=... or export GOOGLE_API_KEY."
            )

        self._llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )
        # Per-instance history; protect with a lock if used from multiple threads.
        self._lock = threading.Lock()

        if start_history is not None:
            self._history: List[BaseMessage] = list(start_history)
        else:
            self._history = [SystemMessage(content=system_text)]

    # -------- Public API --------
    def respond(self, user_text: str) -> str:
        """
        Synchronous single-turn call that appends to history and returns the model's text.
        """
        with self._lock:
            self._history.append(HumanMessage(content=user_text))
            ai_msg: AIMessage = self._llm.invoke(self._history)  # returns AIMessage
            self._history.append(ai_msg)
            return ai_msg.content

    def stream(self, user_text: str) -> Iterable[str]:
        """
        Generator that yields tokens/chunks as they arrive, and appends the final AI message to history.
        """
        with self._lock:
            self._history.append(HumanMessage(content=user_text))
            chunks = []
            for chunk in self._llm.stream(self._history):
                text = getattr(chunk, "content", "") or ""
                chunks.append(text)
                if text:
                    yield text
            full_text = "".join(chunks)
            self._history.append(AIMessage(content=full_text))

    def reset(self, system_text: Optional[str] = None) -> None:
        """
        Clear conversation and optionally set a new system prompt.
        """
        with self._lock:
            text = system_text if system_text is not None else self.system_text
            self._history = [SystemMessage(content=text)]

    def set_system(self, system_text: str) -> None:
        """
        Replace the current system prompt (preserves the rest of history).
        """
        with self._lock:
            # Find first SystemMessage; if none, insert at beginning.
            for i, msg in enumerate(self._history):
                if isinstance(msg, SystemMessage):
                    self._history[i] = SystemMessage(content=system_text)
                    break
            else:
                self._history.insert(0, SystemMessage(content=system_text))

    @property
    def history(self) -> List[BaseMessage]:
        # Return a copy to avoid external mutation
        with self._lock:
            return list(self._history)

    @property
    def system_text(self) -> str:
        with self._lock:
            for msg in self._history:
                if isinstance(msg, SystemMessage):
                    return msg.content
            return ""
