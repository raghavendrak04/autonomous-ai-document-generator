"""
Pydantic request models — defines the shape of incoming API requests.

Validates user input before it reaches the agent, preventing:
- Empty requests
- Excessively long requests
- Invalid data types
"""

from pydantic import BaseModel, Field, field_validator


class AgentRequest(BaseModel):
    """
    Request body for POST /agent endpoint.

    Example:
        {"request": "Create a project proposal for a mobile banking app"}
    """

    request: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="Natural language request describing the document to generate",
        examples=[
            "Create a project proposal for developing a mobile banking application",
            "Write meeting minutes for a Q3 performance review",
        ],
    )

    @field_validator("request")
    @classmethod
    def validate_request_content(cls, v: str) -> str:
        """Ensure the request is meaningful, not just whitespace or gibberish."""
        stripped = v.strip()
        if len(stripped) < 5:
            raise ValueError(
                "Request is too short. Please provide a meaningful description "
                "of the document you want to generate."
            )

        # Check for minimum word count (at least 3 words)
        words = stripped.split()
        if len(words) < 3:
            raise ValueError(
                "Request must contain at least 3 words. "
                "Please describe what document you need."
            )

        return stripped
