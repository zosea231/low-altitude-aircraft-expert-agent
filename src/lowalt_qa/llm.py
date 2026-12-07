from __future__ import annotations

import json
import re
from typing import Any, Literal

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from .config import EndpointConfig, ProviderName, Settings
from .schemas import Completion


ThinkingMode = Literal["off", "light", "deep"]

_THINK_BLOCK = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
_UNCLOSED_THINK = re.compile(r"<think>[\s\S]*$", flags=re.IGNORECASE)
_CODE_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)
_THINK_DIRECTIVE_SUFFIX_RE = re.compile(r"(?:\s*/(?:no_)?think\s*)+$", flags=re.IGNORECASE)

_MODE_MIN_TOKENS: dict[ThinkingMode, int] = {
    "off": 900,
    "light": 1800,
    "deep": 2600,
}


class LLMError(RuntimeError):
    """Raised when an OpenAI-compatible or DeepSeek endpoint fails."""


def strip_thinking(raw_text: str) -> tuple[str, str]:
    """Separate <think>...</think> blocks from final visible content."""
    if not raw_text:
        return "", ""
    thoughts = [match.group(0) for match in _THINK_BLOCK.finditer(raw_text)]
    cleaned = _THINK_BLOCK.sub("", raw_text)
    if "<think>" in cleaned.lower():
        unclosed = _UNCLOSED_THINK.search(cleaned)
        if unclosed:
            thoughts.append(unclosed.group(0))
            cleaned = _UNCLOSED_THINK.sub("", cleaned)
    reasoning = "\n".join(
        re.sub(r"</?think>", "", item, flags=re.IGNORECASE).strip()
        for item in thoughts
        if item.strip()
    )
    return cleaned.strip(), reasoning.strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output."""
    cleaned, _ = strip_thinking(text)
    fence = _CODE_FENCE.search(cleaned)
    candidate = fence.group(1).strip() if fence else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = candidate[start : end + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
            parsed = json.loads(repaired)
            if isinstance(parsed, dict):
                return parsed
    raise ValueError(f"No valid JSON object found in model output: {cleaned[:240]}")


def _prepare_messages_for_thinking(
    messages: list[dict[str, str]],
    *,
    is_local: bool,
    thinking_mode: ThinkingMode,
) -> list[dict[str, str]]:
    copied = [dict(m) for m in messages]
    if not is_local or not copied:
        return copied
    directive = "/no_think" if thinking_mode == "off" else "/think"
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") == "user":
            base_content = _THINK_DIRECTIVE_SUFFIX_RE.sub("", str(copied[idx].get("content", ""))).rstrip()
            copied[idx]["content"] = f"{base_content}\n{directive}"
            break
    return copied


class DualBackendLLMClient:
    """Unified LLM client supporting Local 16k Qwen3-8B (adaptive thinking) and DeepSeek API."""

    def __init__(self, settings: Settings, *, for_judge: bool = False):
        self.settings = settings
        self.for_judge = for_judge
        self._runtime_provider: ProviderName | None = None
        self._runtime_deepseek_key: str | None = None
        self._runtime_deepseek_model: str | None = None

    def configure_runtime(
        self,
        provider: ProviderName,
        *,
        deepseek_api_key: str | None = None,
        deepseek_model: str | None = None,
    ) -> EndpointConfig:
        self._runtime_provider = provider
        if deepseek_api_key is not None and deepseek_api_key.strip():
            self._runtime_deepseek_key = deepseek_api_key.strip()
        if deepseek_model is not None and deepseek_model.strip():
            self._runtime_deepseek_model = deepseek_model.strip()
        return self.active_endpoint()

    def active_endpoint(self, provider_override: ProviderName | None = None) -> EndpointConfig:
        chosen = provider_override or self._runtime_provider
        effective_prov = chosen or (self.settings.judge_provider if self.for_judge else self.settings.llm_provider)
        return self.settings.resolve_endpoint(
            chosen,
            for_judge=self.for_judge,
            api_key_override=self._runtime_deepseek_key if effective_prov == "deepseek" and self._runtime_deepseek_key else None,
            model_override=self._runtime_deepseek_model if effective_prov == "deepseek" and self._runtime_deepseek_model else None,
        )

    def _build_sdk_client(self, endpoint: EndpointConfig, timeout: float | None = None) -> OpenAI:
        if endpoint.provider == "deepseek" and not endpoint.is_configured:
            raise LLMError(
                "DeepSeek API Key 未配置。请在 .env 中配置 DEEPSEEK_API_KEY 或在网页顶部填入有效密钥。"
            )
        effective_timeout = timeout or endpoint.timeout
        # Local 127.0.0.1 must bypass system proxy; DeepSeek uses default/proxy routing
        http_client = (
            httpx.Client(trust_env=False, timeout=effective_timeout)
            if endpoint.provider == "local"
            else None
        )
        return OpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key or "local",
            timeout=effective_timeout,
            max_retries=2,
            http_client=http_client,
        )

    def is_available(self, provider_override: ProviderName | None = None) -> bool:
        endpoint = self.active_endpoint(provider_override)
        if not endpoint.is_configured:
            return False
        try:
            client = self._build_sdk_client(endpoint, timeout=3.0)
            client.models.list()
            return True
        except Exception:
            return False

    def health_info(self) -> dict[str, Any]:
        active = self.active_endpoint()
        local_ep = self.settings.resolve_endpoint("local")
        deepseek_ep = self.active_endpoint("deepseek")
        return {
            "active_provider": active.provider,
            "active_model": active.model,
            "active_base_url": active.base_url,
            "connected": self.is_available(),
            "local_available": self.is_available("local"),
            "deepseek_configured": deepseek_ep.is_configured,
            "deepseek_model": deepseek_ep.model,
            "local_model": local_ep.model,
        }

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
        thinking_mode: ThinkingMode = "off",
        provider_override: ProviderName | None = None,
    ) -> Completion:
        endpoint = self.active_endpoint(provider_override)
        client = self._build_sdk_client(endpoint)

        effective_max = (
            max(max_tokens, _MODE_MIN_TOKENS[thinking_mode])
            if thinking_mode != "off"
            else max_tokens
        )
        prepared_messages = _prepare_messages_for_thinking(
            messages,
            is_local=(endpoint.provider == "local"),
            thinking_mode=thinking_mode,
        )

        kwargs: dict[str, Any] = {
            "model": endpoint.model,
            "messages": prepared_messages,
            "max_tokens": effective_max,
        }
        is_reasoner = "reasoner" in endpoint.model.lower()
        if not is_reasoner:
            kwargs["temperature"] = temperature
        if json_mode and not is_reasoner and endpoint.provider == "deepseek":
            kwargs["response_format"] = {"type": "json_object"}
        if endpoint.provider == "local":
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": thinking_mode != "off"}
            }

        try:
            response = client.chat.completions.create(**kwargs)
        except APIStatusError as exc:
            if endpoint.provider == "local" and "extra_body" in kwargs:
                kwargs.pop("extra_body", None)
                try:
                    response = client.chat.completions.create(**kwargs)
                except Exception as retry_exc:
                    raise LLMError(f"{endpoint.provider} LLM HTTP error: {retry_exc}") from retry_exc
            else:
                raise LLMError(f"{endpoint.provider} LLM HTTP {exc.status_code}: {exc.message}") from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise LLMError(f"{endpoint.provider} LLM endpoint unavailable ({endpoint.base_url}): {exc}") from exc
        except Exception as exc:
            raise LLMError(f"{endpoint.provider} LLM call failed: {exc}") from exc

        if not response.choices:
            raise LLMError(f"{endpoint.provider} LLM returned empty choices")

        message = response.choices[0].message
        raw_content = str(message.content or "")
        cleaned_text, inline_reasoning = strip_thinking(raw_content)
        extra_reasoning = str(getattr(message, "reasoning_content", "") or "").strip()
        reasoning = "\n".join(part for part in (extra_reasoning, inline_reasoning) if part)

        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0

        # Guard: if thinking consumed the entire generation window leaving visible text empty, converge with thinking="off"
        if thinking_mode != "off" and not cleaned_text and reasoning:
            retry_comp = self.complete(
                messages,
                temperature=temperature,
                max_tokens=max(900, min(max_tokens, 1600)),
                json_mode=json_mode,
                thinking_mode="off",
                provider_override=provider_override,
            )
            return Completion(
                text=retry_comp.text,
                reasoning=reasoning,
                prompt_tokens=prompt_tokens + retry_comp.prompt_tokens,
                completion_tokens=completion_tokens + retry_comp.completion_tokens,
                provider=retry_comp.provider,
                model=retry_comp.model,
            )

        return Completion(
            text=cleaned_text,
            reasoning=reasoning,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider=endpoint.provider,
            model=endpoint.model,
        )

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 800,
        thinking_mode: ThinkingMode = "off",
        provider_override: ProviderName | None = None,
    ) -> tuple[dict[str, Any], Completion]:
        effective_max = max(max_tokens, 1600) if thinking_mode != "off" else max_tokens
        comp = self.complete(
            messages,
            temperature=0.0,
            max_tokens=effective_max,
            json_mode=True,
            thinking_mode=thinking_mode,
            provider_override=provider_override,
        )
        try:
            return extract_json_object(comp.text), comp
        except ValueError:
            if thinking_mode != "off":
                retry_comp = self.complete(
                    messages,
                    temperature=0.0,
                    max_tokens=max(max_tokens, 900),
                    json_mode=True,
                    thinking_mode="off",
                    provider_override=provider_override,
                )
                merged_comp = Completion(
                    text=retry_comp.text,
                    reasoning=comp.reasoning,
                    prompt_tokens=comp.prompt_tokens + retry_comp.prompt_tokens,
                    completion_tokens=comp.completion_tokens + retry_comp.completion_tokens,
                    provider=retry_comp.provider,
                    model=retry_comp.model,
                )
                return extract_json_object(retry_comp.text), merged_comp
            raise
