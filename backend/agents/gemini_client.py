"""Reusable wrapper around the official Google GenAI SDK (`google-genai`).

Uses `GeminiConfig` (`GEMINI_MODEL`, `GEMINI_TEMPERATURE`, `GEMINI_API_KEY`)
from environment settings without hardcoding model names or exposing API keys.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from config.settings import GeminiConfig

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_KEY_QUERY_RE = re.compile(r"(key|api_key)=([^&\s\"']+)", re.IGNORECASE)
_MAX_CACHE_ENTRIES = 128


class GeminiClientError(RuntimeError):
    """Sanitized exception raised when Gemini API generation or parsing fails."""


def sanitize_error_message(raw_message: str, api_key: str = "") -> str:
    """Redact API keys and query-string tokens from any exception text."""
    cleaned = str(raw_message or "Unknown Gemini API error")
    if api_key and len(api_key) >= 4:
        cleaned = cleaned.replace(api_key, "[REDACTED_API_KEY]")
    cleaned = _KEY_QUERY_RE.sub(r"\1=[REDACTED]", cleaned)
    return cleaned


def _is_transient_gemini_error(exc: BaseException) -> bool:
    """Retry only transient network/rate-limit/5xx errors, never auth or config errors."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    if any(code in msg for code in ("401", "403", "400", "404", "api_key_invalid", "not configured")):
        return False
    return any(tok in msg for tok in ("429", "500", "502", "503", "504", "unavailable", "timeout", "resource_exhausted"))


class GeminiClient:
    """Thin, resilient client managing Gemini API configuration and structured JSON calls."""

    def __init__(
        self,
        config: GeminiConfig,
        transport: Callable[[str, str | None, float, Any | None], str] | None = None,
        enable_cache: bool = True,
    ) -> None:
        self.config = config
        self._client: Any | None = None
        self._transport = transport
        self._enable_cache = enable_cache
        self._structured_cache: dict[str, str] = {}
        self.call_stats: dict[str, int] = {
            "requests": 0,
            "cache_hits": 0,
            "fallbacks": 0,
        }

    def clear_cache(self) -> None:
        """Clear in-memory structured response cache."""
        self._structured_cache.clear()

    def _cache_key(
        self,
        prompt: str,
        system_instruction: str | None,
        temperature: float,
        schema_name: str,
    ) -> str:
        digest = hashlib.sha256(
            f"{self.config.model}|{temperature:.4f}|{schema_name}|{system_instruction or ''}|{prompt}".encode(
                "utf-8"
            )
        ).hexdigest()
        return digest

    def __repr__(self) -> str:
        """Safe string representation that never reveals `api_key`."""
        return (
            f"GeminiClient(model={self.config.model!r}, "
            f"temperature={self.config.temperature}, "
            f"is_configured={self.config.is_configured})"
        )

    @property
    def is_available(self) -> bool:
        """Return True when either an injected test transport or configured API key exists."""
        return self._transport is not None or self.config.is_configured

    def _get_client(self) -> Any:
        """Lazily construct `google.genai.Client` using configured environment credentials."""
        if not self.config.is_configured:
            raise GeminiClientError(
                "GEMINI_API_KEY is not configured. Using deterministic fallback mode."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.config.api_key)
        return self._client

    def _invoke_sdk(
        self,
        prompt: str,
        system_instruction: str | None,
        temperature: float,
        response_schema: Any | None,
    ) -> str:
        if self._transport is not None:
            return self._transport(prompt, system_instruction, temperature, response_schema)

        from google.genai import types

        client = self._get_client()
        cfg_kwargs: dict[str, Any] = {
            "temperature": float(temperature),
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if response_schema is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_schema"] = response_schema

        gen_config = types.GenerateContentConfig(**cfg_kwargs)

        @retry(
            retry=retry_if_exception(_is_transient_gemini_error),
            stop=stop_after_attempt(2),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=2.0),
            reraise=True,
        )
        def _call() -> Any:
            return client.models.generate_content(
                model=self.config.model,
                contents=prompt,
                config=gen_config,
            )

        response = _call()
        text = getattr(response, "text", None)
        if not text or not str(text).strip():
            raise GeminiClientError("Gemini returned an empty response body.")
        return str(text)

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a plain-text response using the configured `GEMINI_MODEL`."""
        temp = self.config.temperature if temperature is None else float(temperature)
        try:
            return self._invoke_sdk(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temp,
                response_schema=None,
            )
        except GeminiClientError:
            raise
        except Exception as exc:
            safe_msg = sanitize_error_message(str(exc), self.config.api_key)
            logger.warning("Gemini text generation failed (%s): %s", type(exc).__name__, safe_msg)
            raise GeminiClientError(safe_msg) from None

    def generate_structured(
        self,
        prompt: str,
        response_schema: Any,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate schema-constrained JSON output for deterministic agent parsing."""
        temp = self.config.temperature if temperature is None else float(temperature)
        schema_name = getattr(response_schema, "__name__", str(response_schema))
        cache_key = self._cache_key(prompt, system_instruction, temp, schema_name)
        if self._enable_cache and cache_key in self._structured_cache:
            self.call_stats["cache_hits"] += 1
            return self._structured_cache[cache_key]

        self.call_stats["requests"] += 1
        try:
            raw_json = self._invoke_sdk(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temp,
                response_schema=response_schema,
            )
            if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
                response_schema.model_validate_json(raw_json)
            else:
                import json

                json.loads(raw_json)
            if self._enable_cache:
                if len(self._structured_cache) >= _MAX_CACHE_ENTRIES:
                    oldest_key = next(iter(self._structured_cache))
                    self._structured_cache.pop(oldest_key, None)
                self._structured_cache[cache_key] = raw_json
            return raw_json
        except GeminiClientError:
            self.call_stats["fallbacks"] += 1
            raise
        except ValidationError as exc:
            self.call_stats["fallbacks"] += 1
            safe_msg = sanitize_error_message(str(exc), self.config.api_key)
            logger.warning("Gemini structured output failed schema validation: %s", safe_msg)
            raise GeminiClientError(f"Invalid structured JSON from Gemini: {safe_msg}") from None
        except Exception as exc:
            self.call_stats["fallbacks"] += 1
            safe_msg = sanitize_error_message(str(exc), self.config.api_key)
            logger.warning("Gemini structured call failed (%s): %s", type(exc).__name__, safe_msg)
            raise GeminiClientError(safe_msg) from None

    def generate_parsed(
        self,
        prompt: str,
        response_schema: type[SchemaT],
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> SchemaT:
        """Generate and parse a validated Pydantic model instance from Gemini."""
        raw_json = self.generate_structured(
            prompt=prompt,
            response_schema=response_schema,
            system_instruction=system_instruction,
            temperature=temperature,
        )
        return response_schema.model_validate_json(raw_json)
