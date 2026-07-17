"""
Abstract LLM interface — defines the contract all LLM clients must follow.

This abstraction lets us swap LLM providers (Gemini, Groq, Ollama)
without changing any agent code. The agent talks to this interface,
never directly to a specific provider.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseLLMClient(ABC):
    """
    Abstract base class for LLM clients.

    Any LLM provider (Gemini, Groq, OpenAI, Ollama) must implement:
    - complete(): For free-text generation
    - complete_json(): For structured JSON output
    """

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:
        """
        Generate a free-text completion.

        Args:
            messages: List of {"role": "user"|"system", "content": "..."}
            temperature: Creativity level (0.0 = deterministic, 1.0 = creative)

        Returns:
            Generated text string
        """
        pass

    @abstractmethod
    async def complete_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """
        Generate a structured JSON completion.

        Args:
            messages: List of {"role": "user"|"system", "content": "..."}
            temperature: Lower = more deterministic for structured output

        Returns:
            Parsed JSON as a Python dict
        """
        pass
