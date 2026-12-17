# backend/app/shared/llm_client.py
"""
Shared LLM Client — provider-agnostic text/vision generation with
primary -> fallback routing, retry/backoff, and structured JSON output.

Used exclusively by:
  - pipeline/agents/vlm_agent.py      (generate_vision)
  - pipeline/stages/judge.py          (generate_json / generate_text)

Routing (fixed per VisionForge MVP architecture):
  judge -> primary: groq/openai/gpt-oss-20b   | fallback: gemini/gemini-3.5-flash
  vlm   -> primary: gemini/gemini-3.5-flash   | fallback: groq/qwen/qwen3.8-27b
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Optional, Protocol, TypeVar

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.core.config import settings

logger = logging.getLogger("visionforge.llm_client")

T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class LLMProvider(str, Enum):
    GROQ = "groq"
    GEMINI = "gemini"


class LLMCapability(str, Enum):
    TEXT = "text"
    VISION = "vision"


class LLMTask(str, Enum):
    JUDGE = "judge"
    VLM = "vlm"


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    UNKNOWN = "unknown"


class ResponseFormat(str, Enum):
    TEXT = "text"
    JSON = "json"


# --------------------------------------------------------------------------- #
# Data models
# --------------------------------------------------------------------------- #


class ImageInput(BaseModel):
    source: str = Field(..., description="Local file path or base64-encoded payload")
    mime_type: str = Field(..., description="e.g. image/jpeg, image/png")


class LLMMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str


class LLMRequest(BaseModel):
    task: LLMTask
    capability: LLMCapability
    messages: list[LLMMessage]
    images: Optional[list[ImageInput]] = None
    model: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 2048
    response_format: ResponseFormat = ResponseFormat.TEXT
    inspection_id: Optional[str] = None
    stage_name: Optional[str] = None
    preferred_provider: Optional[LLMProvider] = None


class LLMResponse(BaseModel, Generic[T]):
    provider: LLMProvider
    model: str
    content: str
    parsed: Optional[dict[str, Any]] = None
    finish_reason: FinishReason
    latency_ms: float
    attempt: int
    used_fallback: bool


class LLMErrorInfo(BaseModel):
    provider: LLMProvider
    model: str
    code: str
    message: str
    retryable: bool
    attempt: int
    failover_available: bool


class LLMClientError(Exception):
    """Raised when all configured providers/models are exhausted."""

    def __init__(self, message: str, errors: list[LLMErrorInfo]) -> None:
        super().__init__(message)
        self.errors = errors


# --------------------------------------------------------------------------- #
# Provider configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProviderConfig:
    provider: LLMProvider
    api_key: str
    base_url: str
    text_model: str
    vision_model: str
    timeout_seconds: float = 10.0
    max_retries: int = 3
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 8.0


@dataclass(frozen=True)
class ModelRoute:
    provider: LLMProvider
    model: str


@dataclass(frozen=True)
class TaskRouting:
    primary: ModelRoute
    fallback: ModelRoute


@dataclass(frozen=True)
class ModelRouting:
    judge: TaskRouting
    vlm: TaskRouting


DEFAULT_ROUTING = ModelRouting(
    judge=TaskRouting(
        primary=ModelRoute(
            provider=LLMProvider.GROQ,
            model=getattr(settings, "GROQ_JUDGE_MODEL", "openai/gpt-oss-20b"),
        ),
        fallback=ModelRoute(
            provider=LLMProvider.GEMINI,
            model=getattr(settings, "GEMINI_JUDGE_MODEL", "gemini-2.5-flash"),
        ),
    ),
    vlm=TaskRouting(
        primary=ModelRoute(
            provider=LLMProvider.GEMINI,
            model=getattr(settings, "GEMINI_VLM_MODEL", "gemini-2.5-flash"),
        ),
        fallback=ModelRoute(
            provider=LLMProvider.GROQ,
            model=getattr(settings, "GROQ_VLM_MODEL", "qwen/qwen3.8-27b"),
        ),
    ),
)


@dataclass(frozen=True)
class LLMClientConfig:
    groq: ProviderConfig
    gemini: ProviderConfig
    max_retries: int = 3
    request_timeout_seconds: float = 30.0
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 8.0
    routing: ModelRouting = field(default_factory=lambda: DEFAULT_ROUTING)


def build_default_config() -> LLMClientConfig:
    """Build provider config from environment/settings (no secrets logged)."""
    groq_cfg = ProviderConfig(
        provider=LLMProvider.GROQ,
        api_key=settings.GROQ_API_KEY,
        base_url=settings.GROQ_BASE_URL or "https://api.groq.com/openai/v1",
        text_model=settings.GROQ_JUDGE_MODEL or "openai/gpt-oss-20b",
        vision_model=settings.GROQ_VLM_MODEL or "qwen/qwen3.8-27b",
        timeout_seconds=getattr(settings, "LLM_TIMEOUT_SECONDS", 30.0),
        max_retries=getattr(settings, "LLM_MAX_RETRIES", 3),
        initial_backoff_seconds=getattr(settings, "LLM_INITIAL_BACKOFF_SECONDS", 1.0),
        max_backoff_seconds=getattr(settings, "LLM_MAX_BACKOFF_SECONDS", 8.0),
    )
    gemini_cfg = ProviderConfig(
        provider=LLMProvider.GEMINI,
        api_key=settings.GEMINI_API_KEY,
        base_url=settings.GEMINI_BASE_URL
        or "https://generativelanguage.googleapis.com/v1beta",
        text_model=settings.GEMINI_JUDGE_MODEL or "gemini-2.5-flash",
        vision_model=settings.GEMINI_VLM_MODEL or "gemini-2.5-flash",
        timeout_seconds=getattr(settings, "LLM_TIMEOUT_SECONDS", 30.0),
        max_retries=getattr(settings, "LLM_MAX_RETRIES", 3),
        initial_backoff_seconds=getattr(settings, "LLM_INITIAL_BACKOFF_SECONDS", 1.0),
        max_backoff_seconds=getattr(settings, "LLM_MAX_BACKOFF_SECONDS", 8.0),
    )
    return LLMClientConfig(
        groq=groq_cfg,
        gemini=gemini_cfg,
        max_retries=getattr(settings, "LLM_MAX_RETRIES", 3),
        request_timeout_seconds=getattr(settings, "LLM_TIMEOUT_SECONDS", 30.0),
        initial_backoff_seconds=getattr(settings, "LLM_INITIAL_BACKOFF_SECONDS", 1.0),
        max_backoff_seconds=getattr(settings, "LLM_MAX_BACKOFF_SECONDS", 8.0),
        routing=DEFAULT_ROUTING,
    )


# --------------------------------------------------------------------------- #
# Provider client protocol + implementations
# --------------------------------------------------------------------------- #


class LLMProviderClient(Protocol):
    provider: LLMProvider

    async def generate_text(self, request: LLMRequest, model: str) -> LLMResponse: ...

    async def generate_vision(self, request: LLMRequest, model: str) -> LLMResponse: ...

    async def health_check(self) -> bool: ...


def _extract_retryable(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


def _redact_secrets(text: str) -> str:
    """Strip API keys and bearer tokens before logging or storing errors."""
    redacted = re.sub(r"([?&]key=)[^&\s\"']+", r"\1[REDACTED]", text)
    return re.sub(r"(Bearer\s+)[^\s\"']+", r"\1[REDACTED]", redacted)


class BaseProviderClient:
    """Shared HTTP plumbing for provider clients."""

    provider: LLMProvider

    def __init__(self, config: ProviderConfig, client: httpx.AsyncClient) -> None:
        self._config = config
        self._client = client

    async def _post_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        json_body: dict[str, Any],
    ) -> tuple[dict[str, Any], int, float]:
        """POST with exponential backoff + jitter. Returns (body, attempt, latency_ms)."""
        attempt = 0
        last_exc: Exception | None = None
        backoff = self._config.initial_backoff_seconds

        if not self._config.api_key or not self._config.api_key.strip():
            raise LLMProviderHTTPError(
                provider=self.provider,
                status_code=0,
                message=f"{self.provider.value} API key is not configured",
                retryable=True,
                attempt=0,
            )

        while attempt < self._config.max_retries:
            attempt += 1
            start = time.perf_counter()
            retry_delay: float | None = None
            try:
                response = await self._client.post(
                    url,
                    headers=headers,
                    json=json_body,
                    timeout=self._config.timeout_seconds,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0

                if response.status_code == 200:
                    return response.json(), attempt, latency_ms

                retryable = _extract_retryable(response.status_code)
                body_text = _redact_secrets(response.text[:500])
                logger.warning(
                    "provider=%s status=%s attempt=%s retryable=%s body=%s",
                    self.provider.value,
                    response.status_code,
                    attempt,
                    retryable,
                    body_text,
                )

                if response.status_code in (401, 403):
                    raise LLMProviderHTTPError(
                        provider=self.provider,
                        status_code=response.status_code,
                        message=body_text,
                        retryable=False,
                        attempt=attempt,
                        retry_after_seconds=120.0,
                    )

                # For 502/503/504 (high demand spike / server overloaded):
                # Fast-fail immediately so backup provider takes over instantly without stalling
                if response.status_code in (502, 503, 504):
                    logger.info(
                        "provider=%s returned status=%s (%s); fast-failing to trigger backup provider immediately",
                        self.provider.value,
                        response.status_code,
                        "high demand/server error",
                    )
                    raise LLMProviderHTTPError(
                        provider=self.provider,
                        status_code=response.status_code,
                        message=body_text,
                        retryable=True,
                        attempt=attempt,
                        retry_after_seconds=15.0,
                    )

                # Check if provider explicitly reported a cooldown duration (e.g. Gemini / Groq 429)
                if response.status_code == 429:
                    retry_after_hdr = response.headers.get("retry-after")
                    if retry_after_hdr:
                        try:
                            retry_delay = float(retry_after_hdr)
                        except ValueError:
                            pass
                    if retry_delay is None:
                        m = re.search(r"(?:retry|try again) in ([0-9.]+)\s*s", body_text, re.IGNORECASE)
                        if m:
                            try:
                                retry_delay = float(m.group(1))
                            except ValueError:
                                pass

                    # If quota requires a long wait (> 15s), fast-fail immediately so failover triggers instantly
                    if retry_delay is not None and retry_delay > 15.0:
                        logger.info(
                            "provider=%s quota cooldown is %.1fs (>15s); fast-failing to trigger backup provider immediately",
                            self.provider.value,
                            retry_delay,
                        )
                        raise LLMProviderHTTPError(
                            provider=self.provider,
                            status_code=response.status_code,
                            message=body_text,
                            retryable=True,
                            attempt=attempt,
                            retry_after_seconds=min(retry_delay, 120.0),
                        )

                if not retryable or attempt >= self._config.max_retries:
                    raise LLMProviderHTTPError(
                        provider=self.provider,
                        status_code=response.status_code,
                        message=body_text,
                        retryable=retryable,
                        attempt=attempt,
                        retry_after_seconds=30.0 if response.status_code == 429 else None,
                    )

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                safe_err = _redact_secrets(str(exc))
                logger.warning(
                    "provider=%s transport_error=%s attempt=%s (fast-failing to trigger failover)",
                    self.provider.value,
                    safe_err,
                    attempt,
                )
                # Transport / timeout error — fail fast to let backup provider execute immediately
                raise LLMProviderHTTPError(
                    provider=self.provider,
                    status_code=0,
                    message=f"transport error: {safe_err}",
                    retryable=True,
                    attempt=attempt,
                    retry_after_seconds=20.0,
                ) from exc

            # Calculate sleep: if provider requested a short delay (<=5s), wait that exact duration
            if retry_delay is not None and retry_delay <= 5.0:
                sleep_for = min(retry_delay + 0.5, self._config.max_backoff_seconds)
            else:
                sleep_for = min(
                    backoff + random.uniform(0, backoff * 0.25),
                    self._config.max_backoff_seconds,
                )
            await asyncio.sleep(sleep_for)
            backoff = min(backoff * 2, self._config.max_backoff_seconds)

        # Should be unreachable, but guards against falling through the loop.
        raise LLMProviderHTTPError(
            provider=self.provider,
            status_code=0,
            message=f"exhausted retries: {last_exc}",
            retryable=False,
            attempt=attempt,
        )


class LLMProviderHTTPError(Exception):
    def __init__(
        self,
        provider: LLMProvider,
        status_code: int,
        message: str,
        retryable: bool,
        attempt: int,
        retry_after_seconds: float | None = None,
    ) -> None:
        safe_msg = _redact_secrets(message)
        super().__init__(safe_msg)
        self.provider = provider
        self.status_code = status_code
        self.message = safe_msg
        self.retryable = retryable
        self.attempt = attempt
        self.retry_after_seconds = retry_after_seconds


class GroqProviderClient(BaseProviderClient):
    provider = LLMProvider.GROQ

    async def generate_text(self, request: LLMRequest, model: str) -> LLMResponse:
        url = f"{self._config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.response_format == ResponseFormat.JSON:
            body["response_format"] = {"type": "json_object"}

        raw, attempt, latency_ms = await self._post_with_retry(url, headers, body)
        return self._parse_openai_style(raw, model, attempt, latency_ms, request)

    async def generate_vision(self, request: LLMRequest, model: str) -> LLMResponse:
        url = f"{self._config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
        }
        content_blocks: list[dict[str, Any]] = []
        text_parts = "\n".join(m.content for m in request.messages if m.role == "user")
        if text_parts:
            content_blocks.append({"type": "text", "text": text_parts})
        for img in request.images or []:
            content_blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._to_data_url(img)},
                }
            )

        # Cap max_tokens to 512 for Groq vision requests to stay within OTPM rate limits
        max_tokens = min(request.max_tokens, 512) if request.max_tokens else 512

        system_messages = [m.model_dump() for m in request.messages if m.role == "system"]
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                *system_messages,
                {"role": "user", "content": content_blocks},
            ],
            "temperature": request.temperature,
            "max_tokens": max_tokens,
        }
        if request.response_format == ResponseFormat.JSON:
            body["response_format"] = {"type": "json_object"}

        raw, attempt, latency_ms = await self._post_with_retry(url, headers, body)
        return self._parse_openai_style(raw, model, attempt, latency_ms, request)

    async def health_check(self) -> bool:
        url = f"{self._config.base_url}/models"
        headers = {"Authorization": f"Bearer {self._config.api_key}"}
        try:
            response = await self._client.get(
                url, headers=headers, timeout=self._config.timeout_seconds
            )
            return response.status_code == 200
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning("groq health_check failed: %s", _redact_secrets(str(exc)))
            return False

    @staticmethod
    def _to_data_url(image: ImageInput) -> str:
        if image.source.startswith("http://") or image.source.startswith("https://"):
            return image.source
        if image.source.startswith("data:"):
            return image.source
        mime = image.mime_type or "image/jpeg"
        return f"data:{mime};base64,{image.source}"

    @staticmethod
    def _parse_openai_style(
        raw: dict[str, Any],
        model: str,
        attempt: int,
        latency_ms: float,
        request: LLMRequest,
    ) -> LLMResponse:
        choices = raw.get("choices") or []
        if not choices:
            raise LLMProviderHTTPError(
                provider=LLMProvider.GROQ,
                status_code=200,
                message="empty choices array in response",
                retryable=False,
                attempt=attempt,
            )
        choice = choices[0]
        content = choice.get("message", {}).get("content", "") or ""
        finish_reason_raw = choice.get("finish_reason", "stop")
        finish_reason = _map_finish_reason(finish_reason_raw)

        parsed = None
        if request.response_format == ResponseFormat.JSON:
            parsed = _safe_json_loads(content)

        return LLMResponse(
            provider=LLMProvider.GROQ,
            model=model,
            content=content,
            parsed=parsed,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            attempt=attempt,
            used_fallback=False,
        )


class GeminiProviderClient(BaseProviderClient):
    provider = LLMProvider.GEMINI

    async def generate_text(self, request: LLMRequest, model: str) -> LLMResponse:
        return await self._generate(request, model, images=None)

    async def generate_vision(self, request: LLMRequest, model: str) -> LLMResponse:
        return await self._generate(request, model, images=request.images)

    async def _generate(
        self,
        request: LLMRequest,
        model: str,
        images: Optional[list[ImageInput]],
    ) -> LLMResponse:
        url = f"{self._config.base_url}/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._config.api_key,
        }

        parts: list[dict[str, Any]] = []
        user_text = "\n".join(m.content for m in request.messages if m.role != "system")
        if user_text:
            parts.append({"text": user_text})
        for img in images or []:
            raw_b64 = img.source
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            parts.append(
                {
                    "inline_data": {
                        "mime_type": img.mime_type or "image/jpeg",
                        "data": raw_b64,
                    }
                }
            )

        system_text = "\n".join(m.content for m in request.messages if m.role == "system")

        gen_config: dict[str, Any] = {
            "temperature": request.temperature,
            "maxOutputTokens": max(request.max_tokens or 1024, 4096),
        }
        if request.response_format == ResponseFormat.JSON:
            gen_config["responseMimeType"] = "application/json"
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_config,
        }
        if system_text:
            body["systemInstruction"] = {"parts": [{"text": system_text}]}

        raw, attempt, latency_ms = await self._post_with_retry(url, headers, body)
        return self._parse_gemini_response(raw, model, attempt, latency_ms, request)

    async def health_check(self) -> bool:
        url = f"{self._config.base_url}/models"
        try:
            response = await self._client.get(
                url,
                headers={"x-goog-api-key": self._config.api_key},
                timeout=self._config.timeout_seconds,
            )
            return response.status_code == 200
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning("gemini health_check failed: %s", _redact_secrets(str(exc)))
            return False

    @staticmethod
    def _parse_gemini_response(
        raw: dict[str, Any],
        model: str,
        attempt: int,
        latency_ms: float,
        request: LLMRequest,
    ) -> LLMResponse:
        candidates = raw.get("candidates") or []
        if not candidates:
            block_reason = raw.get("promptFeedback", {}).get("blockReason")
            raise LLMProviderHTTPError(
                provider=LLMProvider.GEMINI,
                status_code=200,
                message=f"no candidates returned (blockReason={block_reason})",
                retryable=False,
                attempt=attempt,
            )
        candidate = candidates[0]
        content_parts = candidate.get("content", {}).get("parts", [])
        content = "".join(p.get("text", "") for p in content_parts)
        finish_reason_raw = candidate.get("finishReason", "STOP")
        finish_reason = _map_finish_reason(finish_reason_raw.lower())

        parsed = None
        if request.response_format == ResponseFormat.JSON:
            parsed = _safe_json_loads(content)

        return LLMResponse(
            provider=LLMProvider.GEMINI,
            model=model,
            content=content,
            parsed=parsed,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            attempt=attempt,
            used_fallback=False,
        )


def _map_finish_reason(raw: str) -> FinishReason:
    mapping = {
        "stop": FinishReason.STOP,
        "length": FinishReason.LENGTH,
        "max_tokens": FinishReason.LENGTH,
        "content_filter": FinishReason.CONTENT_FILTER,
        "safety": FinishReason.CONTENT_FILTER,
    }
    return mapping.get(raw, FinishReason.UNKNOWN)


def _safe_json_loads(content: str) -> Optional[dict[str, Any]]:
    """Robustly parse JSON from LLM responses that may contain markdown, prose, or trailing commas."""
    import re

    cleaned = content.strip()

    # 1. Strip markdown code fences: ```json ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # 2. Try direct parse first
    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
        if isinstance(result, list) and result and isinstance(result[0], dict):
            return result[0]
        logger.warning("parsed JSON is not an object: %s", type(result))
        return None
    except json.JSONDecodeError:
        pass

    # 3. Balanced JSON object scan via JSONDecoder.raw_decode from first `{`
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _end = decoder.raw_decode(cleaned, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    # 4. Fallback: Extract { ... } block with trailing-comma repair
    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        candidate = re.sub(r",\s*([}\]])", r"\1", brace_match.group(0))
        try:
            result = json.loads(candidate)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    # 5. One more attempt: fix trailing commas on the full cleaned text
    try:
        fixed = re.sub(r",\s*([}\]])", r"\1", cleaned)
        result = json.loads(fixed)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    logger.warning(
        "failed to parse JSON content after all recovery attempts. "
        "Raw content (first 500 chars): %s",
        content[:500],
    )
    return None


# --------------------------------------------------------------------------- #
# LLMClient — public shared-service interface
# --------------------------------------------------------------------------- #


class LLMClient:
    """
    Provider-agnostic LLM/VLM client with task-based primary -> fallback
    routing, retry/backoff, and structured JSON parsing.

    This is the ONLY place provider/API-specific logic should live.
    Agents and pipeline stages must call this client rather than
    talking to Groq/Gemini directly.
    """

    def __init__(
        self,
        config: Optional[LLMClientConfig] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._config = config or build_default_config()
        self._owns_http_client = http_client is None
        self._http_client = http_client or httpx.AsyncClient()

        self._providers: dict[LLMProvider, LLMProviderClient] = {
            LLMProvider.GROQ: GroqProviderClient(self._config.groq, self._http_client),
            LLMProvider.GEMINI: GeminiProviderClient(self._config.gemini, self._http_client),
        }
        self._vlm_counter: int = 0
        self._cooldown_until: dict[LLMProvider, float] = {}
        self._state_lock = asyncio.Lock()

    def is_in_cooldown(self, provider: LLMProvider) -> bool:
        return time.monotonic() < self._cooldown_until.get(provider, 0.0)

    def _record_cooldown(self, provider: LLMProvider, exc: LLMProviderHTTPError) -> None:
        if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0:
            duration = exc.retry_after_seconds
        elif exc.status_code in (401, 403):
            duration = 120.0
        elif exc.status_code == 429 or exc.status_code >= 500 or exc.status_code == 0:
            duration = 20.0
        else:
            return
        self._cooldown_until[provider] = time.monotonic() + duration

    async def aclose(self) -> None:
        if self._owns_http_client:
            await self._http_client.aclose()

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    def _route_for(self, task: LLMTask) -> TaskRouting:
        if task == LLMTask.JUDGE:
            return self._config.routing.judge
        if task == LLMTask.VLM:
            return self._config.routing.vlm
        raise ValueError(f"Unknown task for routing: {task}")

    async def _dispatch(
        self,
        request: LLMRequest,
        capability: LLMCapability,
    ) -> LLMResponse:
        routing = self._route_for(request.task)

        if request.task == LLMTask.VLM:
            if request.preferred_provider == LLMProvider.GROQ:
                primary_route = ModelRoute(
                    provider=LLMProvider.GROQ,
                    model=self._config.groq.vision_model,
                )
                fallback_route = ModelRoute(
                    provider=LLMProvider.GEMINI,
                    model=self._config.gemini.vision_model,
                )
            elif request.preferred_provider == LLMProvider.GEMINI:
                primary_route = ModelRoute(
                    provider=LLMProvider.GEMINI,
                    model=self._config.gemini.vision_model,
                )
                fallback_route = ModelRoute(
                    provider=LLMProvider.GROQ,
                    model=self._config.groq.vision_model,
                )
            else:
                # 50/50 Round-Robin Load Balancing between Gemini and Groq
                async with self._state_lock:
                    self._vlm_counter += 1
                    turn = self._vlm_counter
                if turn % 2 == 1:
                    # Odd: Gemini primary, Groq fallback
                    primary_route = routing.primary
                    fallback_route = routing.fallback
                else:
                    # Even: Groq primary, Gemini fallback
                    primary_route = ModelRoute(
                        provider=LLMProvider.GROQ,
                        model=self._config.groq.vision_model,
                    )
                    fallback_route = ModelRoute(
                        provider=LLMProvider.GEMINI,
                        model=self._config.gemini.vision_model,
                    )
            candidates: list[tuple[ModelRoute, bool]] = [
                (primary_route, False),
                (fallback_route, True),
            ]
        else:
            candidates: list[tuple[ModelRoute, bool]] = [
                (routing.primary, False),
                (routing.fallback, True),
            ]
        errors: list[LLMErrorInfo] = []

        active_candidates = [
            (route, is_fallback)
            for route, is_fallback in candidates
            if not self.is_in_cooldown(route.provider)
        ]
        if not active_candidates:
            for route, _ in candidates:
                errors.append(
                    LLMErrorInfo(
                        provider=route.provider,
                        model=route.model,
                        code="circuit_open",
                        message=f"Provider {route.provider.value} in cooldown after prior failure",
                        retryable=True,
                        attempt=0,
                        failover_available=False,
                    )
                )
            raise LLMClientError(
                message=(
                    f"All providers in cooldown for task={request.task.value} "
                    f"capability={capability.value}"
                ),
                errors=errors,
            )

        for idx, (route, is_fallback) in enumerate(active_candidates):
            model = request.model if (request.model and not is_fallback) else route.model
            client = self._providers[route.provider]
            failover_available = idx < len(active_candidates) - 1

            try:
                logger.info(
                    "llm_dispatch task=%s capability=%s provider=%s model=%s "
                    "fallback=%s inspection_id=%s stage=%s",
                    request.task.value,
                    capability.value,
                    route.provider.value,
                    model,
                    is_fallback,
                    request.inspection_id,
                    request.stage_name,
                )
                if capability == LLMCapability.VISION:
                    response = await client.generate_vision(request, model)
                else:
                    response = await client.generate_text(request, model)

                # If JSON was requested but parsing failed, treat as provider error
                # so we can failover to the next provider
                if (
                    request.response_format == ResponseFormat.JSON
                    and response.parsed is None
                ):
                    repaired = _safe_json_loads(response.content)
                    if repaired is None and failover_available:
                        logger.warning(
                            "provider=%s returned invalid JSON for task=%s; "
                            "attempting failover",
                            route.provider.value,
                            request.task.value,
                        )
                        raise LLMProviderHTTPError(
                            provider=route.provider,
                            status_code=200,
                            message="response content could not be parsed as JSON",
                            retryable=True,
                            attempt=response.attempt,
                        )
                    elif repaired is not None:
                        response = response.model_copy(update={"parsed": repaired})

                self._cooldown_until.pop(route.provider, None)
                return response.model_copy(update={"used_fallback": is_fallback})

            except LLMProviderHTTPError as exc:
                self._record_cooldown(exc.provider, exc)
                errors.append(
                    LLMErrorInfo(
                        provider=exc.provider,
                        model=model,
                        code=str(exc.status_code) if exc.status_code else "transport_error",
                        message=exc.message,
                        retryable=exc.retryable,
                        attempt=exc.attempt,
                        failover_available=failover_available,
                    )
                )
                logger.error(
                    "llm_provider_failed provider=%s model=%s code=%s "
                    "message=%s failover_available=%s",
                    exc.provider.value,
                    model,
                    exc.status_code,
                    exc.message,
                    failover_available,
                )
                continue

        raise LLMClientError(
            message=(
                f"All providers exhausted for task={request.task.value} "
                f"capability={capability.value}"
            ),
            errors=errors,
        )

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        """Text generation with task-based routing (primarily used by AI Judge)."""
        if request.capability != LLMCapability.TEXT:
            request = request.model_copy(update={"capability": LLMCapability.TEXT})
        return await self._dispatch(request, LLMCapability.TEXT)

    async def generate_vision(self, request: LLMRequest) -> LLMResponse:
        """Multimodal generation with task-based routing (used by VLM Agent)."""
        if request.capability != LLMCapability.VISION:
            request = request.model_copy(update={"capability": LLMCapability.VISION})
        if not request.images:
            raise ValueError("generate_vision requires at least one image in request.images")
        return await self._dispatch(request, LLMCapability.VISION)

    async def generate_json(
        self,
        request: LLMRequest,
        response_model: type[T],
    ) -> tuple[LLMResponse, T]:
        """
        Generate a response and validate it against `response_model`.
        Returns (raw LLMResponse, validated Pydantic instance).
        Raises LLMClientError if all providers fail, or ValidationError
        if the final successful response cannot be parsed into response_model.
        """
        json_request = request.model_copy(update={"response_format": ResponseFormat.JSON})

        if json_request.capability == LLMCapability.VISION:
            response = await self.generate_vision(json_request)
        else:
            response = await self.generate_text(json_request)

        if response.parsed is None:
            # One repair attempt: re-parse raw content defensively.
            repaired = _safe_json_loads(response.content)
            if repaired is None:
                raise LLMClientError(
                    message="Model response was not valid JSON",
                    errors=[
                        LLMErrorInfo(
                            provider=response.provider,
                            model=response.model,
                            code="invalid_json",
                            message="response content could not be parsed as JSON",
                            retryable=False,
                            attempt=response.attempt,
                            failover_available=False,
                        )
                    ],
                )
            response = response.model_copy(update={"parsed": repaired})

        try:
            validated = response_model.model_validate(response.parsed)
        except ValidationError:
            logger.error(
                "llm_json_schema_validation_failed provider=%s model=%s parsed=%s",
                response.provider.value,
                response.model,
                response.parsed,
            )
            raise

        return response, validated

    async def health_check(
        self, provider: Optional[LLMProvider] = None
    ) -> dict[LLMProvider, bool]:
        """Check connectivity for one or all configured providers."""
        targets = [provider] if provider else list(self._providers.keys())
        results: dict[LLMProvider, bool] = {}

        checks = await asyncio.gather(
            *(self._providers[p].health_check() for p in targets),
            return_exceptions=True,
        )
        for p, result in zip(targets, checks):
            if isinstance(result, Exception):
                logger.error("health_check_error provider=%s error=%s", p.value, result)
                results[p] = False
            else:
                results[p] = bool(result)

        return results


# --------------------------------------------------------------------------- #
# Singleton accessor (FastAPI dependency-friendly)
# --------------------------------------------------------------------------- #

_client_singleton: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """FastAPI dependency: returns a process-wide shared LLMClient instance."""
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = LLMClient()
    return _client_singleton


async def shutdown_llm_client() -> None:
    """Call on app shutdown to release the shared httpx client."""
    global _client_singleton
    if _client_singleton is not None:
        await _client_singleton.aclose()
        _client_singleton = None