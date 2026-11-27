"""Reusable wrapper around the official Google GenAI SDK (`google-genai`)."""

from __future__ import annotations

from typing import Any

from config.settings import GeminiConfig


class GeminiClient:
    """Thin, reusable client managing Gemini API configuration and generation calls."""

    def __init__(self, config: GeminiConfig) -> None:
        self.config = config
        self._client: Any | None = None

    def _get_client(self) -> Any:
        """Lazily construct the `google.genai.Client` after validating API key."""
        if not self.config.is_configured:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set a valid key."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.config.api_key)
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a plain-text or JSON string response from Gemini."""
        raise NotImplementedError("Gemini text generation wrapper is not implemented yet.")

    def generate_structured(
        self,
        prompt: str,
        response_schema: Any,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate schema-constrained JSON output for deterministic agent parsing."""
        raise NotImplementedError("Gemini structured output generation is not implemented yet.")
