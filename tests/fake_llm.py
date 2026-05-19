"""Scripted chat model for deterministic agent graph tests."""

from __future__ import annotations

from typing import Any, Callable, Iterator, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolCall
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field


ScriptItem = AIMessage | Callable[[Sequence[BaseMessage]], AIMessage]


class ScriptedChatModel(BaseChatModel):
    """Pops canned AIMessages (or callables) on each invoke."""

    script: list[ScriptItem] = Field(default_factory=list)
    bound_tools: list[BaseTool] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-lab5"

    def bind_tools(self, tools: Sequence[BaseTool | dict], **kwargs: Any) -> Runnable:
        copy = self.model_copy(deep=False)
        copy.bound_tools = list(tools)  # type: ignore[arg-type]
        copy.script = self.script  # shared queue for plan + research + answer
        return copy

    def _next_message(self, messages: Sequence[BaseMessage]) -> AIMessage:
        if not self.script:
            return AIMessage(content="(script exhausted)")
        item = self.script.pop(0)
        if callable(item):
            return item(messages)
        return item

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self._next_message(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])
