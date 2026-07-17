"""
Google Gemini LLM client — primary LLM provider for the agent.

Uses the google-generativeai SDK to communicate with Gemini.
Supports both free-text and structured JSON output modes.
"""

import json
import asyncio
from typing import Any

import google.generativeai as genai

from app.llm.base import BaseLLMClient
from app.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__, settings.log_level)


class GeminiClient(BaseLLMClient):
    """
    Gemini LLM client with JSON mode support.

    Uses gemini-2.0-flash by default — fast, free, and capable of
    structured output which is critical for our agent's planning phase.
    """

    def __init__(self):
        """Initialize the Gemini client with API key from settings."""
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Please add it to your .env file. "
                "Get a free key at: https://aistudio.google.com/apikey"
            )

        genai.configure(api_key=settings.gemini_api_key)
        self.model_name = settings.gemini_model
        logger.info(f"Gemini client initialized with model: {self.model_name}")

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:
        """
        Generate free-text completion using Gemini.

        Converts our standard message format to Gemini's expected format
        and runs the API call in a thread pool to stay async-friendly.
        """
        try:
            model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=genai.GenerationConfig(
                    temperature=temperature,
                ),
            )

            # Convert messages to Gemini format
            prompt = self._build_prompt(messages)

            # Run in executor to keep async
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: model.generate_content(prompt),
            )

            result = response.text.strip()
            logger.debug(f"Gemini response length: {len(result)} chars")
            return result

        except Exception as e:
            logger.error(f"Gemini completion failed: {e}")
            raise

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """
        Generate structured JSON completion using Gemini.

        Uses response_mime_type="application/json" to force valid JSON output.
        Lower temperature (0.3) for more deterministic structured results.
        """
        try:
            model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=genai.GenerationConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            )

            prompt = self._build_prompt(messages)

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: model.generate_content(prompt),
            )

            raw = response.text.strip()

            # Parse JSON — handle markdown code fences if present
            if raw.startswith("```"):
                # Strip ```json ... ``` wrapper
                lines = raw.split("\n")
                raw = "\n".join(lines[1:-1])

            result = json.loads(raw)
            logger.debug(f"Gemini JSON response keys: {list(result.keys()) if isinstance(result, dict) else 'list'}")
            return result

        except json.JSONDecodeError as e:
            logger.error(f"Gemini returned invalid JSON: {e}")
            logger.error(f"Raw response: {raw[:500]}")
            raise ValueError(f"LLM returned invalid JSON: {e}")
        except Exception as e:
            logger.error(f"Gemini JSON completion failed: {e}")
            raise

    def _build_prompt(self, messages: list[dict[str, str]]) -> str:
        """
        Convert standard message format to a single Gemini prompt string.

        Gemini works best with a combined prompt rather than separate
        system/user messages (unlike OpenAI's chat format).
        """
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"[INSTRUCTIONS]\n{content}\n[/INSTRUCTIONS]\n")
            else:
                parts.append(content)

        return "\n\n".join(parts)
