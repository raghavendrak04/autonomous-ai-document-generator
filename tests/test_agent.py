"""
Comprehensive test suite for the Autonomous AI Agent.

Test categories:
    1. Unit tests — individual components in isolation (mocked LLM)
    2. Integration tests — API endpoints
    3. Edge case tests — error handling, validation, boundary conditions

All LLM calls are mocked so tests run fast and without API keys.
"""

import pytest
import json
import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path

from fastapi.testclient import TestClient


# ═══════════════════════════════════════════════════════════════
# Test Fixtures
# ═══════════════════════════════════════════════════════════════


@pytest.fixture
def mock_analysis_response():
    """Mock LLM response for request analysis (Phase 1)."""
    return {
        "document_type": "project_proposal",
        "key_topics": ["mobile banking", "timeline", "budget"],
        "complexity": "medium",
        "assumptions": ["Regional bank with 50k customers"],
        "title": "Mobile Banking Application — Project Proposal",
    }


@pytest.fixture
def mock_plan_response():
    """Mock LLM response for task planning (Phase 2)."""
    return {
        "steps": [
            {
                "step_number": 1,
                "description": "Write executive summary",
                "tool": "content_writer",
                "section_title": "Executive Summary",
            },
            {
                "step_number": 2,
                "description": "Define project scope",
                "tool": "content_writer",
                "section_title": "Project Scope",
            },
            {
                "step_number": 3,
                "description": "Create project timeline",
                "tool": "data_generator",
                "section_title": "Project Timeline",
            },
        ],
        "estimated_sections": 3,
        "reasoning": "Standard proposal structure with timeline table",
    }


@pytest.fixture
def mock_content_response():
    """Mock LLM response for content writing (Phase 3)."""
    return {
        "section_title": "Executive Summary",
        "content_type": "paragraph",
        "text_content": (
            "This proposal outlines the development of a comprehensive mobile banking "
            "application for Regional Bank. The project aims to deliver a secure, "
            "user-friendly platform that serves the bank's 50,000 customers. "
            "Key features include account management, fund transfers, bill payments, "
            "and real-time notifications. The estimated timeline is 8 months with "
            "a total budget of $450,000."
        ),
        "subsections": None,
    }


@pytest.fixture
def mock_data_response():
    """Mock LLM response for data generation (Phase 3 — tables)."""
    return {
        "section_title": "Project Timeline",
        "content_type": "table",
        "text_content": "The following table outlines the major project milestones.",
        "table_data": [
            ["Phase", "Duration", "Start Date", "End Date"],
            ["Discovery & Planning", "4 weeks", "Jan 2026", "Feb 2026"],
            ["Design", "6 weeks", "Feb 2026", "Mar 2026"],
            ["Development", "16 weeks", "Apr 2026", "Jul 2026"],
            ["Testing", "4 weeks", "Aug 2026", "Aug 2026"],
            ["Deployment", "2 weeks", "Sep 2026", "Sep 2026"],
        ],
    }


@pytest.fixture
def mock_reflection_response():
    """Mock LLM response for reflection (Phase 4)."""
    return {
        "quality_score": 0.85,
        "strengths": [
            "Comprehensive coverage of all requested topics",
            "Professional tone throughout",
            "Specific budget and timeline figures",
        ],
        "issues": ["Could include more risk analysis"],
        "suggestions": ["Add a risk mitigation section"],
        "approved": True,
    }


# ═══════════════════════════════════════════════════════════════
# 1. UNIT TESTS — Request Validation
# ═══════════════════════════════════════════════════════════════


class TestRequestValidation:
    """Test Pydantic request model validation."""

    def test_valid_request(self):
        """Standard valid request should pass validation."""
        from app.models.requests import AgentRequest

        req = AgentRequest(request="Create a project proposal for mobile banking")
        assert req.request == "Create a project proposal for mobile banking"

    def test_empty_request_rejected(self):
        """Empty string should be rejected."""
        from app.models.requests import AgentRequest

        with pytest.raises(Exception):
            AgentRequest(request="")

    def test_whitespace_only_rejected(self):
        """Whitespace-only request should be rejected."""
        from app.models.requests import AgentRequest

        with pytest.raises(Exception):
            AgentRequest(request="     ")

    def test_too_short_rejected(self):
        """Very short request (< 3 words) should be rejected."""
        from app.models.requests import AgentRequest

        with pytest.raises(Exception):
            AgentRequest(request="Hi")

    def test_too_long_rejected(self):
        """Request exceeding 2000 chars should be rejected."""
        from app.models.requests import AgentRequest

        with pytest.raises(Exception):
            AgentRequest(request="x " * 1500)

    def test_valid_complex_request(self):
        """Complex multi-sentence request should pass."""
        from app.models.requests import AgentRequest

        req = AgentRequest(
            request=(
                "We had a meeting about Q3 performance but nobody took notes. "
                "The sales team hit 120% of target but customer complaints doubled. "
                "Create something useful from this."
            )
        )
        assert "Q3 performance" in req.request


# ═══════════════════════════════════════════════════════════════
# 2. UNIT TESTS — Response Models
# ═══════════════════════════════════════════════════════════════


class TestResponseModels:
    """Test Pydantic response model creation."""

    def test_request_analysis_model(self, mock_analysis_response):
        """RequestAnalysis should parse correctly."""
        from app.models.responses import RequestAnalysis

        analysis = RequestAnalysis(**mock_analysis_response)
        assert analysis.document_type == "project_proposal"
        assert len(analysis.key_topics) == 3
        assert analysis.complexity == "medium"

    def test_task_step_model(self):
        """TaskStep should have correct defaults."""
        from app.models.responses import TaskStep, StepStatus

        step = TaskStep(
            step_number=1,
            description="Write intro",
            tool="content_writer",
            section_title="Introduction",
        )
        assert step.status == StepStatus.PENDING
        assert step.output_summary is None

    def test_reflection_result_bounds(self):
        """ReflectionResult quality_score must be 0.0-1.0."""
        from app.models.responses import ReflectionResult

        result = ReflectionResult(
            quality_score=0.85,
            strengths=["good"],
            issues=[],
            suggestions=[],
            approved=True,
        )
        assert 0.0 <= result.quality_score <= 1.0

    def test_reflection_result_invalid_score(self):
        """Score outside 0-1 should be rejected."""
        from app.models.responses import ReflectionResult

        with pytest.raises(Exception):
            ReflectionResult(
                quality_score=1.5,
                strengths=[],
                issues=[],
                suggestions=[],
                approved=True,
            )

    def test_agent_response_success(self):
        """Full success response should construct properly."""
        from app.models.responses import AgentResponse

        resp = AgentResponse(
            status="success",
            message="Done",
            document_url="/documents/test.docx",
            document_filename="test.docx",
            processing_time_seconds=5.2,
        )
        assert resp.status == "success"
        assert resp.document_url is not None

    def test_agent_response_error(self):
        """Error response should work without optional fields."""
        from app.models.responses import AgentResponse

        resp = AgentResponse(
            status="error",
            message="Something went wrong",
        )
        assert resp.status == "error"
        assert resp.document_url is None


# ═══════════════════════════════════════════════════════════════
# 3. UNIT TESTS — Task Planner
# ═══════════════════════════════════════════════════════════════


class TestTaskPlanner:
    """Test the planner's plan parsing and validation logic."""

    def test_parse_valid_plan(self, mock_plan_response):
        """Planner should parse a valid LLM response into a TaskPlan."""
        from app.agent.planner import TaskPlanner

        planner = TaskPlanner(llm_client=MagicMock())
        plan = planner._parse_plan(mock_plan_response)

        assert len(plan.steps) == 3
        assert plan.steps[0].section_title == "Executive Summary"
        assert plan.steps[2].tool == "data_generator"
        assert plan.estimated_sections == 3

    def test_invalid_tool_defaults_to_content_writer(self):
        """Invalid tool names should default to content_writer."""
        from app.agent.planner import TaskPlanner

        planner = TaskPlanner(llm_client=MagicMock())
        response = {
            "steps": [
                {
                    "step_number": 1,
                    "description": "test",
                    "tool": "invalid_tool_name",
                    "section_title": "Test",
                }
            ],
            "estimated_sections": 1,
            "reasoning": "test",
        }
        plan = planner._parse_plan(response)
        assert plan.steps[0].tool == "content_writer"

    def test_plan_step_limit_enforced(self):
        """Plans exceeding max_plan_steps should be trimmed."""
        from app.agent.planner import TaskPlanner

        planner = TaskPlanner(llm_client=MagicMock())
        response = {
            "steps": [
                {
                    "step_number": i,
                    "description": f"step {i}",
                    "tool": "content_writer",
                    "section_title": f"Section {i}",
                }
                for i in range(1, 25)  # 24 steps — way over limit
            ],
            "estimated_sections": 24,
            "reasoning": "test",
        }
        plan = planner._parse_plan(response)
        from app.config import settings
        assert len(plan.steps) <= settings.max_plan_steps

    def test_empty_plan_handling(self):
        """Empty plan should produce zero steps."""
        from app.agent.planner import TaskPlanner

        planner = TaskPlanner(llm_client=MagicMock())
        response = {
            "steps": [],
            "estimated_sections": 0,
            "reasoning": "nothing to do",
        }
        plan = planner._parse_plan(response)
        assert len(plan.steps) == 0

    def test_step_numbering_is_sequential(self, mock_plan_response):
        """Step numbers should be renumbered sequentially starting from 1."""
        from app.agent.planner import TaskPlanner

        planner = TaskPlanner(llm_client=MagicMock())
        plan = planner._parse_plan(mock_plan_response)

        for i, step in enumerate(plan.steps, 1):
            assert step.step_number == i


# ═══════════════════════════════════════════════════════════════
# 4. UNIT TESTS — Reflector
# ═══════════════════════════════════════════════════════════════


class TestReflector:
    """Test the reflector's parsing and quality gating logic."""

    def test_parse_passing_reflection(self, mock_reflection_response):
        """Score above threshold should be approved."""
        from app.agent.reflector import Reflector

        reflector = Reflector(llm_client=MagicMock())
        result = reflector._parse_reflection(mock_reflection_response)

        assert result.quality_score == 0.85
        assert result.approved is True
        assert len(result.strengths) == 3

    def test_parse_failing_reflection(self):
        """Score below threshold should NOT be approved."""
        from app.agent.reflector import Reflector

        reflector = Reflector(llm_client=MagicMock())
        result = reflector._parse_reflection({
            "quality_score": 0.4,
            "strengths": [],
            "issues": ["Missing sections", "Vague content"],
            "suggestions": ["Add more detail"],
            "approved": True,  # LLM says yes, but we override
        })

        assert result.quality_score == 0.4
        assert result.approved is False  # Overridden by threshold check

    def test_score_clamping(self):
        """Scores outside 0-1 should be clamped."""
        from app.agent.reflector import Reflector

        reflector = Reflector(llm_client=MagicMock())

        result = reflector._parse_reflection({
            "quality_score": 1.5,
            "strengths": [],
            "issues": [],
            "suggestions": [],
            "approved": True,
        })
        assert result.quality_score == 1.0

        result = reflector._parse_reflection({
            "quality_score": -0.3,
            "strengths": [],
            "issues": [],
            "suggestions": [],
            "approved": False,
        })
        assert result.quality_score == 0.0


# ═══════════════════════════════════════════════════════════════
# 5. UNIT TESTS — Document Builder
# ═══════════════════════════════════════════════════════════════


class TestDocumentBuilder:
    """Test Word document generation."""

    @pytest.mark.asyncio
    async def test_build_simple_document(self, tmp_path):
        """Document builder should create a valid .docx file."""
        from app.tools.document_builder import DocumentBuilder
        from app.models.responses import SectionContent

        # Override output dir to temp
        builder = DocumentBuilder()
        builder.output_dir = tmp_path

        sections = [
            SectionContent(
                section_title="Introduction",
                content_type="paragraph",
                text_content="This is a test document for the autonomous agent.",
            ),
            SectionContent(
                section_title="Data Overview",
                content_type="table",
                text_content="Below is the data table.",
                table_data=[
                    ["Name", "Value", "Status"],
                    ["Item A", "$100", "Active"],
                    ["Item B", "$200", "Pending"],
                ],
            ),
        ]

        filepath = await builder.build(
            title="Test Document",
            document_type="business_report",
            sections=sections,
        )

        assert os.path.exists(filepath)
        assert filepath.endswith(".docx")

        # Verify file is not empty
        file_size = os.path.getsize(filepath)
        assert file_size > 0
        assert file_size > 1000  # A real docx with content should be > 1KB

    @pytest.mark.asyncio
    async def test_build_empty_sections(self, tmp_path):
        """Should handle empty sections without crashing."""
        from app.tools.document_builder import DocumentBuilder
        from app.models.responses import SectionContent

        builder = DocumentBuilder()
        builder.output_dir = tmp_path

        sections = [
            SectionContent(
                section_title="Empty Section",
                content_type="paragraph",
                text_content="",
            ),
        ]

        filepath = await builder.build(
            title="Empty Test",
            document_type="report",
            sections=sections,
        )

        assert os.path.exists(filepath)

    @pytest.mark.asyncio
    async def test_build_with_subsections(self, tmp_path):
        """Should handle subsections correctly."""
        from app.tools.document_builder import DocumentBuilder
        from app.models.responses import SectionContent

        builder = DocumentBuilder()
        builder.output_dir = tmp_path

        sections = [
            SectionContent(
                section_title="Main Section",
                content_type="paragraph",
                text_content="Main content here.",
                subsections=[
                    {"title": "Sub 1", "content": "First subsection."},
                    {"title": "Sub 2", "content": "Second subsection."},
                ],
            ),
        ]

        filepath = await builder.build(
            title="Subsection Test",
            document_type="report",
            sections=sections,
        )

        assert os.path.exists(filepath)

    @pytest.mark.asyncio
    async def test_build_with_bullet_lists(self, tmp_path):
        """Should correctly format bullet points."""
        from app.tools.document_builder import DocumentBuilder
        from app.models.responses import SectionContent

        builder = DocumentBuilder()
        builder.output_dir = tmp_path

        sections = [
            SectionContent(
                section_title="Features",
                content_type="paragraph",
                text_content=(
                    "Key features include:\n"
                    "• Account management\n"
                    "• Fund transfers\n"
                    "• Bill payments\n"
                    "- Real-time notifications"
                ),
            ),
        ]

        filepath = await builder.build(
            title="Bullet Test",
            document_type="report",
            sections=sections,
        )

        assert os.path.exists(filepath)

    def test_generate_safe_filename(self):
        """Filenames should be safe for all OS."""
        from app.tools.document_builder import DocumentBuilder

        builder = DocumentBuilder()

        # Normal title
        fn = builder._generate_filename("My Business Report")
        assert ".docx" in fn
        assert " " not in fn  # spaces replaced

        # Title with special chars
        fn = builder._generate_filename("Report: Q3/Q4 [Final]")
        assert "/" not in fn
        assert "\\" not in fn
        assert "[" not in fn


# ═══════════════════════════════════════════════════════════════
# 6. UNIT TESTS — Prompt Templates
# ═══════════════════════════════════════════════════════════════


class TestPromptTemplates:
    """Test that prompt functions return valid message structures."""

    def test_analysis_prompt_structure(self):
        """Analysis prompt should have system + user messages."""
        from app.agent.prompts import get_analysis_prompt

        messages = get_analysis_prompt("Create a business report")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "business report" in messages[1]["content"]

    def test_planning_prompt_includes_context(self):
        """Planning prompt should include analysis context."""
        from app.agent.prompts import get_planning_prompt

        messages = get_planning_prompt(
            user_request="Create a proposal",
            document_type="project_proposal",
            key_topics=["banking", "mobile"],
            complexity="medium",
            assumptions=["50k users"],
            title="Banking App Proposal",
        )

        content = messages[1]["content"]
        assert "project_proposal" in content
        assert "banking" in content
        assert "50k users" in content

    def test_reflection_prompt_includes_content(self):
        """Reflection prompt should include all sections for review."""
        from app.agent.prompts import get_reflection_prompt

        messages = get_reflection_prompt(
            user_request="Create a report",
            document_type="business_report",
            document_title="Q3 Report",
            plan_summary="Step 1: Write intro",
            sections_summary="## Intro\nThis is the introduction.",
        )

        content = messages[1]["content"]
        assert "Q3 Report" in content
        assert "Intro" in content

    def test_content_writing_prompt_with_previous_context(self):
        """Content prompt should include previous sections."""
        from app.agent.prompts import get_content_writing_prompt

        messages = get_content_writing_prompt(
            section_title="Scope",
            step_description="Define scope",
            document_type="proposal",
            document_title="Test",
            key_topics=["banking"],
            previous_sections=["[Intro]: We are building a banking app."],
            user_request="Create proposal",
        )

        content = messages[1]["content"]
        assert "banking app" in content


# ═══════════════════════════════════════════════════════════════
# 7. UNIT TESTS — Config
# ═══════════════════════════════════════════════════════════════


class TestConfig:
    """Test configuration loading."""

    def test_settings_defaults(self):
        """Default settings should be valid."""
        from app.config import settings

        assert settings.max_plan_steps == 10
        assert settings.reflection_threshold == 0.7
        assert settings.max_retries == 2
        assert settings.gemini_model == "gemini-2.0-flash"

    def test_ensure_output_dir_creates_directory(self, tmp_path):
        """ensure_output_dir should create the directory."""
        from app.config import Settings

        s = Settings(output_dir=str(tmp_path / "test_outputs"))
        path = s.ensure_output_dir()
        assert path.exists()
        assert path.is_dir()


# ═══════════════════════════════════════════════════════════════
# 8. UNIT TESTS — Tool Registry
# ═══════════════════════════════════════════════════════════════


class TestToolRegistry:
    """Test the tool registry pattern."""

    def test_register_and_get(self):
        """Should register and retrieve tools."""
        from app.tools.registry import ToolRegistry

        registry = ToolRegistry()
        mock_fn = lambda x: x
        registry.register("test_tool", mock_fn)

        assert registry.has_tool("test_tool")
        assert registry.get("test_tool") is mock_fn

    def test_get_missing_tool_raises(self):
        """Getting an unregistered tool should raise KeyError."""
        from app.tools.registry import ToolRegistry

        registry = ToolRegistry()
        with pytest.raises(KeyError, match="not found"):
            registry.get("nonexistent")

    def test_list_tools(self):
        """list_tools should return all registered names."""
        from app.tools.registry import ToolRegistry

        registry = ToolRegistry()
        registry.register("tool_a", lambda: None)
        registry.register("tool_b", lambda: None)

        tools = registry.list_tools()
        assert "tool_a" in tools
        assert "tool_b" in tools
        assert len(tools) == 2


# ═══════════════════════════════════════════════════════════════
# 9. UNIT TESTS — LLM Fallback/Retry
# ═══════════════════════════════════════════════════════════════


class TestResilientLLMClient:
    """Test retry logic."""

    @pytest.mark.asyncio
    async def test_success_on_first_try(self):
        """Should return result immediately on success."""
        from app.llm.fallback import ResilientLLMClient

        mock_client = AsyncMock()
        mock_client.complete.return_value = "Hello"

        resilient = ResilientLLMClient(mock_client)
        result = await resilient.complete([{"role": "user", "content": "hi"}])

        assert result == "Hello"
        assert mock_client.complete.call_count == 1

    @pytest.mark.asyncio
    async def test_retry_on_value_error(self):
        """Should retry on ValueError (JSON parse failure)."""
        from app.llm.fallback import ResilientLLMClient

        mock_client = AsyncMock()
        mock_client.complete_json.side_effect = [
            ValueError("bad json"),
            {"key": "value"},  # succeeds on second try
        ]

        resilient = ResilientLLMClient(mock_client)
        resilient.max_retries = 2
        result = await resilient.complete_json(
            [{"role": "user", "content": "test"}]
        )

        assert result == {"key": "value"}
        assert mock_client.complete_json.call_count == 2

    @pytest.mark.asyncio
    async def test_fatal_error_no_retry(self):
        """Fatal errors (auth) should NOT be retried."""
        from app.llm.fallback import ResilientLLMClient

        mock_client = AsyncMock()
        mock_client.complete.side_effect = PermissionError("auth failed")

        resilient = ResilientLLMClient(mock_client)
        with pytest.raises(PermissionError):
            await resilient.complete([{"role": "user", "content": "test"}])

        assert mock_client.complete.call_count == 1  # No retry


# ═══════════════════════════════════════════════════════════════
# 10. INTEGRATION TEST — API Endpoints
# ═══════════════════════════════════════════════════════════════


class TestAPIEndpoints:
    """Test FastAPI endpoints with mocked agent."""

    def test_health_check(self):
        """Health endpoint should return 200."""
        from app.main import app

        client = TestClient(app)
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_invalid_request_rejected(self):
        """Empty/invalid request should return 422."""
        from app.main import app

        client = TestClient(app)
        response = client.post("/agent", json={"request": ""})

        assert response.status_code == 422

    def test_missing_request_field(self):
        """Missing 'request' field should return 422."""
        from app.main import app

        client = TestClient(app)
        response = client.post("/agent", json={})

        assert response.status_code == 422

    def test_document_not_found(self):
        """Requesting a nonexistent document should return 404."""
        from app.main import app

        client = TestClient(app)
        response = client.get("/documents/nonexistent.docx")

        assert response.status_code == 404

    def test_path_traversal_blocked(self):
        """Path traversal attempts should be blocked."""
        from app.main import app

        client = TestClient(app)
        # Test direct path traversal in filename
        response = client.get("/documents/..%5C..%5Cetc%5Cpasswd")
        assert response.status_code in (400, 404)  # Blocked or not found

        # Also test backslash traversal
        response2 = client.get("/documents/test..\\secret.docx")
        assert response2.status_code in (400, 404)
