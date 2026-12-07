"""Async LLM client abstraction.

Only the OpenAI ``/chat/completions`` contract is assumed, which makes the
service portable across OpenAI, Azure gateways, vLLM, Together, Groq and
Ollama. Tests inject a scripted implementation of the ``LLMClient`` protocol.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from config import LLMSettings, Settings
from telemetry import get_logger

logger = get_logger("llm")

Role = Literal["system", "user", "assistant"]
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """Raised when the LLM endpoint fails after exhausting retries."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMNotConfiguredError(LLMError):
    """Raised when no API key/endpoint is available for the configured provider."""


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str

    def as_payload(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@runtime_checkable
class LLMClient(Protocol):
    """Minimal async chat interface used by every agent node."""

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str: ...

    async def aclose(self) -> None: ...


class OpenAICompatibleClient:
    """Thin async client with bounded retries and exponential backoff."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1400,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not base_url:
            msg = "llm.base_url must be set for the openai-compatible provider"
            raise LLMNotConfiguredError(msg)
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._api_key = api_key
        self._max_retries = max_retries
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s),
            headers=headers,
            transport=transport,
        )

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> str:
        if not messages:
            msg = "messages must not be empty"
            raise ValueError(msg)
        payload: dict[str, Any] = {
            "model": model or self._model,
            "messages": [message.as_payload() for message in messages],
            "temperature": self._default_temperature if temperature is None else temperature,
            "max_tokens": self._default_max_tokens if max_tokens is None else max_tokens,
        }
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.post(self._endpoint, json=payload)
            except httpx.HTTPError as exc:  # network/timeouts are retryable
                last_error = exc
                await self._backoff(attempt)
                continue
            if response.status_code in _RETRYABLE_STATUS:
                last_error = LLMError(
                    f"LLM endpoint returned {response.status_code}", status_code=response.status_code
                )
                await self._backoff(attempt, retry_after=response.headers.get("Retry-After"))
                continue
            if response.status_code >= 400:
                body = response.text[:500]
                raise LLMError(
                    f"LLM request failed with {response.status_code}: {body}",
                    status_code=response.status_code,
                )
            return self._extract_content(response)
        msg = f"LLM request failed after {self._max_retries + 1} attempts: {last_error}"
        raise LLMError(msg)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _backoff(self, attempt: int, retry_after: str | None = None) -> None:
        delay = min(0.5 * (2**attempt), 8.0)
        if retry_after:
            try:
                delay = min(max(float(retry_after), 0.0), 10.0)
            except ValueError:
                pass
        logger.debug("retrying LLM call", extra={"extra_fields": {"attempt": attempt}})
        await asyncio.sleep(delay)

    @staticmethod
    def _extract_content(response: httpx.Response) -> str:
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            msg = "LLM endpoint returned a non-JSON body"
            raise LLMError(msg) from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            msg = "LLM response is missing choices[0].message.content"
            raise LLMError(msg) from exc
        if isinstance(content, list):  # some gateways return content parts
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            msg = "LLM returned empty content"
            raise LLMError(msg)
        return content


def build_llm(settings: Settings) -> LLMClient:
    """Build the client for the configured provider, failing loudly if unconfigured."""
    if settings.llm.provider == "none":
        msg = "llm.provider is 'none'; no LLM calls are possible"
        raise LLMNotConfiguredError(msg)
    api_key = settings.llm_api_key
    if api_key is None and settings.llm.provider != "ollama":
        msg = (
            "OPENAI_API_KEY is not set. Export it or place it in .env "
            "(see .env.example) before starting the service."
        )
        raise LLMNotConfiguredError(msg)
    return OpenAICompatibleClient(
        base_url=settings.llm.base_url,
        model=settings.llm.model,
        api_key=api_key,
        timeout_s=settings.llm.timeout_s,
        max_retries=settings.llm.max_retries,
        default_temperature=settings.llm.temperature,
        default_max_tokens=settings.llm.max_tokens,
    )


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in ``text``.

    Models frequently wrap JSON in prose or code fences; this handles both.
    Raises ``ValueError`` when no parseable structure is present.
    """
    cleaned = _FENCE_RE.sub("", text.strip())
    for candidate in (cleaned, _balanced_json(cleaned)):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    msg = f"no JSON object found in model output: {text[:200]!r}"
    raise ValueError(msg)


def _balanced_json(text: str) -> str | None:
    start_positions = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not start_positions:
        return None
    start = min(start_positions)
    opening = text[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def placeholder_llm_settings() -> LLMSettings:
    """Convenience factory used by tests and offline tooling."""
    return LLMSettings()
