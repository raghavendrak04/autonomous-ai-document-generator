"""
LLM fallback and retry logic — resilient LLM communication.

Wraps the primary LLM client with:
- Exponential backoff retries for transient failures
- Error classification (retryable vs fatal)
- Detailed logging for debugging
"""

import asyncio
from typing import Any

from app.llm.base import BaseLLMClient
from app.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__, settings.log_level)


class ResilientLLMClient(BaseLLMClient):
    """
    Wraps an LLM client with retry logic and error recovery.

    Retry strategy: exponential backoff (1s, 2s, 4s...)
    This handles rate limits, temporary API outages, and network hiccups.
    """

    def __init__(self, primary_client: BaseLLMClient):
        """
        Initialize with a primary LLM client.

        Args:
            primary_client: The main LLM client (e.g., GeminiClient)
        """
        self.primary = primary_client
        self.max_retries = settings.max_retries

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:
        """Complete with retry logic for free-text generation."""
        return await self._retry(
            self.primary.complete,
            messages=messages,
            temperature=temperature,
        )

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """Complete with retry logic for JSON generation."""
        return await self._retry(
            self.primary.complete_json,
            messages=messages,
            temperature=temperature,
        )

    async def _retry(self, fn, **kwargs) -> Any:
        """
        Execute a function with smart retry logic.

        - Rate limits (429): wait 15s (respects 5 req/min free tier)
        - JSON parse errors: wait 1s, 2s, 4s (exponential)
        - Transient (500/503): wait 2s, 4s, 8s (exponential)
        """
        last_exception = None
        max_attempts = self.max_retries + 1

        for attempt in range(max_attempts):
            try:
                return await fn(**kwargs)

            except ValueError as e:
                # JSON parse errors — retryable
                last_exception = e
                if attempt < max_attempts - 1:
                    wait_time = 2 ** attempt  # 1s, 2s, 4s
                    logger.warning(
                        f"Attempt {attempt + 1} failed (ValueError): {e}. "
                        f"Retrying in {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)

            except Exception as e:
                error_str = str(e).lower()

                # Rate limit errors — wait longer (respect 5 req/min)
                if "rate" in error_str or "429" in error_str or "quota" in error_str:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        # Parse retry_delay from error if available
                        wait_time = 15  # Default: wait 15s for rate limits
                        if "per_minute" in error_str or "perminute" in error_str:
                            wait_time = 15
                        elif "per_day" in error_str or "perday" in error_str:
                            # Daily limit — no point retrying
                            logger.error(f"Daily quota exhausted: {e}")
                            raise
                        logger.warning(
                            f"Rate limited (attempt {attempt + 1}). "
                            f"Waiting {wait_time}s before retry..."
                        )
                        await asyncio.sleep(wait_time)
                    continue

                # Transient server errors — retry with backoff
                if "500" in error_str or "503" in error_str or "timeout" in error_str:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        wait_time = 2 ** (attempt + 1)  # 2s, 4s, 8s
                        logger.warning(
                            f"Transient error (attempt {attempt + 1}). "
                            f"Retrying in {wait_time}s..."
                        )
                        await asyncio.sleep(wait_time)
                    continue

                # Fatal errors (auth, invalid model, etc.) — don't retry
                logger.error(f"Fatal error, not retrying: {e}")
                raise

        # All retries exhausted
        logger.error(
            f"All {max_attempts} attempts failed. "
            f"Last error: {last_exception}"
        )
        raise last_exception

