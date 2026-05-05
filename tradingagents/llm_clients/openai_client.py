import os
from typing import Any, Optional, List

import openai as _openai
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.language_models.chat_models import ChatResult
from langchain_openai import ChatOpenAI

from .base_client import BaseLLMClient, normalize_content
from .validators import validate_model


class NormalizedChatOpenAI(ChatOpenAI):
    """ChatOpenAI wrapper that normalizes typed content blocks to text.

    For DeepSeek thinking mode, preserves reasoning_content in
    AIMessage.additional_kwargs so it can be passed back in multi-turn
    conversations.
    """

    def invoke(self, input, config=None, **kwargs):
        if self._needs_reasoning_patch():
            self._patch_input_messages(input)
        response = super().invoke(input, config, **kwargs)
        return normalize_content(response)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._needs_reasoning_patch():
            self._patch_messages_in_place(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _create_chat_result(
        self,
        response: dict | _openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        if not self._needs_reasoning_patch():
            return result
        # Inject reasoning_content from raw API response into AIMessage
        response_dict = response if isinstance(response, dict) else response.model_dump()
        choices = response_dict.get("choices", [])
        for i, gen in enumerate(result.generations):
            if not isinstance(gen.message, AIMessage):
                continue
            if "reasoning_content" in gen.message.additional_kwargs:
                continue
            reasoning = ""
            if i < len(choices):
                msg_dict = choices[i].get("message", {}) if isinstance(choices[i], dict) else {}
                reasoning = msg_dict.get("reasoning_content", "")
            gen.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _get_request_payload(self, messages, *, stop=None, **kwargs):
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        # Inject reasoning_content into assistant messages in the payload
        if self._needs_reasoning_patch():
            for msg_dict in payload.get("messages", []):
                if msg_dict.get("role") == "assistant" and "reasoning_content" not in msg_dict:
                    msg_dict["reasoning_content"] = ""
        return payload

    def _needs_reasoning_patch(self) -> bool:
        extra = getattr(self, "extra_body", None) or {}
        return extra.get("thinking", {}).get("type") == "enabled"

    def _patch_messages_in_place(self, messages: list[BaseMessage]) -> None:
        """Ensure every AIMessage has reasoning_content in additional_kwargs."""
        for msg in messages:
            if isinstance(msg, AIMessage) and "reasoning_content" not in msg.additional_kwargs:
                msg.additional_kwargs["reasoning_content"] = ""

    def _patch_input_messages(self, input) -> Any:
        """Add reasoning_content to AIMessages that lack it."""
        if isinstance(input, list):
            for msg in input:
                if isinstance(msg, AIMessage) and "reasoning_content" not in msg.additional_kwargs:
                    msg.additional_kwargs["reasoning_content"] = ""
        elif hasattr(input, "to_messages"):
            for msg in input.to_messages():
                if isinstance(msg, AIMessage) and "reasoning_content" not in msg.additional_kwargs:
                    msg.additional_kwargs["reasoning_content"] = ""
        elif hasattr(input, "messages"):
            for msg in input.messages:
                if isinstance(msg, AIMessage) and "reasoning_content" not in msg.additional_kwargs:
                    msg.additional_kwargs["reasoning_content"] = ""
        return input


_PASSTHROUGH_KWARGS = (
    "temperature",
    "max_tokens",
    "timeout",
    "max_retries",
    "callbacks",
    "http_client",
    "http_async_client",
    "reasoning_effort",
)

_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4")

_PROVIDER_CONFIG = {
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "glm": ("https://open.bigmodel.cn/api/paas/v4/", "ZHIPU_API_KEY"),
    "qianfan": ("https://qianfan.baidubce.com/v2", "QIANFAN_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "aihubmix": ("https://aihubmix.com/v1", "AIHUBMIX_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
    "custom_openai": (None, "CUSTOM_OPENAI_API_KEY"),
}


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI and OpenAI-compatible providers."""

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        provider: str = "openai",
        **kwargs,
    ):
        super().__init__(model, base_url, **kwargs)
        self.provider = provider.lower()

    def get_llm(self) -> Any:
        self.warn_if_unknown_model()
        llm_kwargs = {"model": self.model}

        if self.provider in _PROVIDER_CONFIG:
            default_base_url, api_key_env = _PROVIDER_CONFIG[self.provider]
            llm_kwargs["base_url"] = self.base_url or default_base_url
            if api_key_env:
                api_key = self.kwargs.get("api_key") or os.environ.get(api_key_env)
                if api_key:
                    llm_kwargs["api_key"] = api_key
            else:
                llm_kwargs["api_key"] = "ollama"
        elif self.base_url:
            llm_kwargs["base_url"] = self.base_url
            api_key = self.kwargs.get("api_key") or os.environ.get("OPENAI_API_KEY")
            if api_key:
                llm_kwargs["api_key"] = api_key

        for key in _PASSTHROUGH_KWARGS:
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        # DeepSeek thinking mode
        if self.provider == "deepseek":
            llm_kwargs.setdefault("extra_body", {})
            llm_kwargs["extra_body"]["thinking"] = {"type": "enabled", "budget_tokens": 8192}

        # OpenAI reasoning models (o1/o3/o4): drop unsupported temperature, apply reasoning_effort
        if any(self.model.startswith(p) for p in _REASONING_MODEL_PREFIXES):
            llm_kwargs.pop("temperature", None)
            if "reasoning_effort" not in llm_kwargs:
                llm_kwargs["reasoning_effort"] = "high"

        return NormalizedChatOpenAI(**llm_kwargs)

    def validate_model(self) -> bool:
        return validate_model(self.provider, self.model)
