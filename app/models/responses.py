"""
Pydantic response models — defines the shape of API responses.

Every piece of data the agent produces has a defined structure.
This makes the API self-documenting and ensures consistent output.
"""

from typing import Optional
from pydantic import BaseModel, Field
from enum import Enum


class StepStatus(str, Enum):
    """Status of an individual task step."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    REVISED = "revised"


class RequestAnalysis(BaseModel):
    """Result of analyzing the user's request (Phase 1)."""

    document_type: str = Field(
        description="Type of document to generate (e.g., 'project_proposal', 'meeting_minutes')"
    )
    key_topics: list[str] = Field(
        description="Main topics/subjects extracted from the request"
    )
    complexity: str = Field(
        description="Estimated complexity: 'simple', 'medium', 'complex'"
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions the agent made for ambiguous requests"
    )
    title: str = Field(
        description="Suggested document title"
    )


class TaskStep(BaseModel):
    """A single step in the agent's execution plan."""

    step_number: int = Field(description="Order of execution (1-based)")
    description: str = Field(description="What this step does")
    tool: str = Field(description="Tool to use: 'content_writer', 'data_generator'")
    section_title: str = Field(description="Title of the document section this step creates")
    status: StepStatus = Field(default=StepStatus.PENDING)
    output_summary: Optional[str] = Field(
        default=None,
        description="Brief summary of what this step produced"
    )


class TaskPlan(BaseModel):
    """The agent's full execution plan (Phase 2)."""

    steps: list[TaskStep] = Field(description="Ordered list of tasks to execute")
    estimated_sections: int = Field(description="Number of document sections to create")
    reasoning: str = Field(description="Why the agent chose this plan")


class SectionContent(BaseModel):
    """Content generated for one document section (Phase 3)."""

    section_title: str = Field(description="Section heading")
    content_type: str = Field(
        description="Type: 'paragraph', 'bullet_list', 'numbered_list', 'table'"
    )
    text_content: str = Field(
        default="",
        description="Main text content (for paragraphs, lists)"
    )
    table_data: Optional[list[list[str]]] = Field(
        default=None,
        description="Table data as list of rows (first row = headers)"
    )
    subsections: Optional[list[dict]] = Field(
        default=None,
        description="Nested subsections with title and content"
    )


class ReflectionResult(BaseModel):
    """Result of the reflection/self-check phase (Phase 4)."""

    quality_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall quality score (0.0 = terrible, 1.0 = perfect)"
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="What the agent did well"
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Problems found during review"
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Specific improvement suggestions"
    )
    approved: bool = Field(
        description="Whether the content passes quality threshold"
    )


class ExecutionLog(BaseModel):
    """Log entry for one executed step — used in final response."""

    step_number: int
    description: str
    status: StepStatus
    tool_used: str
    output_summary: str
    duration_seconds: float


class AgentResponse(BaseModel):
    """
    Complete response from POST /agent endpoint.

    Contains the full trace of the agent's work:
    - What it understood (analysis)
    - What it planned (plan)
    - What it did (execution_log)
    - How it reviewed itself (reflection)
    - Where to get the document (document_url)
    """

    status: str = Field(description="'success' or 'error'")
    message: str = Field(description="Human-readable summary of what happened")

    # Agent trace — transparency into the autonomous process
    request_analysis: Optional[RequestAnalysis] = Field(
        default=None,
        description="How the agent interpreted the request"
    )
    execution_plan: Optional[list[TaskStep]] = Field(
        default=None,
        description="The TODO list the agent created for itself"
    )
    execution_log: Optional[list[ExecutionLog]] = Field(
        default=None,
        description="What the agent actually did, step by step"
    )
    reflection: Optional[ReflectionResult] = Field(
        default=None,
        description="Agent's self-assessment of its output quality"
    )

    # Output
    document_url: Optional[str] = Field(
        default=None,
        description="URL to download the generated .docx file"
    )
    document_filename: Optional[str] = Field(
        default=None,
        description="Filename of the generated document"
    )
    processing_time_seconds: Optional[float] = Field(
        default=None,
        description="Total time to process the request"
    )
