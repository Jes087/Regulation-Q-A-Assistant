"""Thin LLM interface — provider swappable (plan rule: swap only with a reason).

Week 1 ships GeminiLLM. The interface is deliberately tiny: one method that
takes a prompt + response schema and returns validated structured output.
An OllamaLLM (local) or an OpenAI-compatible client slots in here without
touching the pipeline.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the provider fails or returns unparseable output."""


class BaseLLM(ABC):
    name: str

    @abstractmethod
    def generate_structured(self, system_instruction: str, user_prompt: str, schema: type[T]) -> T:
        """Return a validated instance of `schema` built from the model's JSON output."""


class GeminiLLM(BaseLLM):
    """Google Gemini via the google-genai SDK, with native structured output."""

    def __init__(self) -> None:
        from google import genai  # imported here so config errors surface first

        from google.genai import types as genai_types

        self._genai_types = genai_types
        settings = get_settings()
        if not settings.gemini_api_key:
            raise LLMError(
                "GEMINI_API_KEY is empty — add it to .env (free key: aistudio.google.com)"
            )
        # request timeout lives on the HTTP layer (ms); fall back gracefully
        # if this SDK version's HttpOptions doesn't support it
        try:
            self._client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=genai_types.HttpOptions(timeout=int(settings.llm_timeout_seconds * 1000)),
            )
        except Exception:  # noqa: BLE001 — unknown kwarg on some SDK versions
            self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_model
        self.name = self._model

    def generate_structured(self, system_instruction: str, user_prompt: str, schema: type[T]) -> T:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=self._genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,  # grounded Q&A wants determinism, not creativity
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
        except Exception as exc:  # network, quota, auth -> one clear error type
            raise LLMError(f"Gemini request failed: {exc}") from exc

        if not response.text:
            raise LLMError("Gemini returned an empty response")

        try:
            return schema.model_validate_json(response.text)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMError(f"Gemini output did not match the schema: {exc}") from exc


def get_llm() -> BaseLLM:
    """Factory — extend with providers via a settings switch later."""
    return GeminiLLM()
