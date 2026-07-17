"""
Application configuration — loads settings from environment variables.

Uses pydantic-settings to validate and type-check all config values.
All secrets (API keys) come from .env file, never hardcoded.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Central configuration for the autonomous agent application."""

    # --- LLM Configuration ---
    gemini_api_key: str = Field(
        default="",
        description="Google Gemini API key from aistudio.google.com",
    )
    gemini_model: str = Field(
        default="gemini-2.0-flash",
        description="Gemini model to use for inference",
    )

    # --- Agent Configuration ---
    max_plan_steps: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum number of steps the planner can generate",
    )
    reflection_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum quality score to pass reflection (0.0-1.0)",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retry attempts for failed LLM calls",
    )

    # --- Server Configuration ---
    output_dir: str = Field(
        default="outputs",
        description="Directory to save generated .docx files",
    )
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }

    def ensure_output_dir(self) -> Path:
        """Create the output directory if it doesn't exist."""
        path = Path(self.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


# Singleton settings instance — import this everywhere
settings = Settings()
