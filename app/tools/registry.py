"""
Tool registry — maps tool names to callable functions.

The agent's planner outputs tool names (strings). The registry
translates those strings into actual function calls. This decouples
the planner's decisions from the tool implementations.

Think of it as a phone book: the planner looks up "content_writer"
and the registry returns the function that writes content.
"""

from typing import Callable, Any

from app.utils.logger import setup_logger
from app.config import settings

logger = setup_logger(__name__, settings.log_level)


class ToolRegistry:
    """
    Registry of tools the agent can use during execution.

    Tools are registered as name → function pairs.
    The executor asks for a tool by name, the registry returns the function.
    """

    def __init__(self):
        self._tools: dict[str, Callable] = {}

    def register(self, name: str, func: Callable) -> None:
        """Register a tool function under a given name."""
        self._tools[name] = func
        logger.debug(f"Registered tool: {name}")

    def get(self, name: str) -> Callable:
        """
        Get a tool function by name.

        Args:
            name: Tool name (e.g., "content_writer")

        Returns:
            The callable tool function

        Raises:
            KeyError: If tool name is not registered
        """
        if name not in self._tools:
            available = ", ".join(self._tools.keys())
            raise KeyError(
                f"Tool '{name}' not found. Available tools: {available}"
            )
        return self._tools[name]

    def list_tools(self) -> list[str]:
        """Return list of all registered tool names."""
        return list(self._tools.keys())

    def has_tool(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools
