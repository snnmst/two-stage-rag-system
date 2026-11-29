"""Resilient LLM client with exponential backoff retry and token usage tracking."""

from __future__ import annotations

import logging
import random
import time
from typing import Any

from langchain_openai import ChatOpenAI

from finsage.config import LLMConfig
from finsage.schemas import LLMResponse

logger = logging.getLogger(__name__)

RETRYABLE_ERROR_MARKERS = (
    "400",
    "429",
    "503",
    "rate limit",
    "quota",
    "timeout",
    "provider returned",
)


def _extract_content(response: Any) -> str:
    content = response.content if hasattr(response, "content") else str(response)
    if isinstance(content, list):
        parts = [
            str(item.get("text", item)) if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "\n".join(parts)
    return str(content)


def _extract_tokens(response: Any) -> tuple[int, int]:
    try:
        usage = response.response_metadata.get("token_usage", {})
        return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    except Exception:
        return 0, 0


class LLMClient:
    """Thin production wrapper around ChatOpenAI with jittered exponential backoff."""

    def __init__(self, config: LLMConfig) -> None:
        if not config.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Export it in your environment or .env file."
            )
        self.config = config
        self._client = ChatOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            model=config.model_name,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            default_headers={
                "HTTP-Referer": config.http_referer,
                "X-Title": config.app_title,
            },
        )

    def invoke(self, prompt: str, max_attempts: int | None = None) -> LLMResponse:
        """Invoke the LLM with retries on transient provider and rate-limit errors."""
        attempts = max_attempts or self.config.max_retries
        for attempt in range(attempts):
            try:
                raw_response = self._client.invoke(prompt)
                content = _extract_content(raw_response)
                if '"code":400' in content:
                    raise ValueError(f"Provider 400 embedded in response: {content[:200]}")
                prompt_tokens, completion_tokens = _extract_tokens(raw_response)
                return LLMResponse(
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            except Exception as exc:
                err_lower = str(exc).lower()
                is_retryable = any(marker in err_lower for marker in RETRYABLE_ERROR_MARKERS)
                if is_retryable and attempt < attempts - 1:
                    wait_sec = (2**attempt) * random.uniform(0.8, 1.5)
                    logger.warning(
                        "LLM call failed (attempt %d/%d): %s. Retrying in %.1fs.",
                        attempt + 1,
                        attempts,
                        str(exc)[:100],
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                else:
                    logger.error("LLM call failed permanently after %d attempts: %s", attempt + 1, exc)
                    raise
        raise RuntimeError("Unreachable retry loop exit")
