"""
Agent Orchestrator — the central controller of the autonomous agent.

This is the BRAIN of the system. It coordinates the 5-phase pipeline:

    Phase 1: ANALYZE  → Understand the request
    Phase 2: PLAN     → Create a task list
    Phase 3: EXECUTE  → Run each task
    Phase 4: REFLECT  → Self-check quality
    Phase 5: GENERATE → Build the Word document

The orchestrator owns the full lifecycle of a request and returns
a complete trace of everything the agent did.
"""

import time
from typing import Optional

from app.llm.base import BaseLLMClient
from app.llm.gemini_client import GeminiClient
from app.llm.fallback import ResilientLLMClient
from app.agent.planner import TaskPlanner
from app.agent.executor import TaskExecutor
from app.agent.reflector import Reflector
from app.agent.prompts import get_analysis_prompt
from app.tools.document_builder import DocumentBuilder
from app.models.responses import (
    AgentResponse,
    RequestAnalysis,
    TaskPlan,
    ReflectionResult,
    StepStatus,
)
from app.config import settings
from app.utils.logger import setup_logger, log_execution_time

logger = setup_logger(__name__, settings.log_level)


class AgentOrchestrator:
    """
    Central controller for the autonomous AI agent.

    Coordinates all phases of the agent pipeline and produces
    the final response with full execution trace.
    """

    def __init__(self):
        """Initialize all agent components."""
        # LLM layer — Gemini with retry wrapper
        primary_llm = GeminiClient()
        self.llm = ResilientLLMClient(primary_llm)

        # Agent components
        self.planner = TaskPlanner(self.llm)
        self.executor = TaskExecutor(self.llm)
        self.reflector = Reflector(self.llm)
        self.doc_builder = DocumentBuilder()

        logger.info("Agent orchestrator initialized")

    async def process(self, user_request: str) -> AgentResponse:
        """
        Process a user request through the full 5-phase pipeline.

        This is the main entry point. It runs:
        1. Analyze → 2. Plan → 3. Execute → 4. Reflect → 5. Generate

        Args:
            user_request: Natural language request from the user

        Returns:
            AgentResponse with full execution trace and document URL
        """
        total_start = time.perf_counter()
        logger.info(f"Processing request: {user_request[:100]}...")

        try:
            # ═══════════════════════════════════════════
            # Phase 1: ANALYZE the request
            # ═══════════════════════════════════════════
            logger.info("=" * 50)
            logger.info("PHASE 1: ANALYZE")
            logger.info("=" * 50)
            analysis = await self._analyze_request(user_request)
            logger.info(
                f"Analysis: type={analysis.document_type}, "
                f"topics={analysis.key_topics}, "
                f"complexity={analysis.complexity}"
            )

            # ═══════════════════════════════════════════
            # Phase 2: PLAN the execution
            # ═══════════════════════════════════════════
            logger.info("=" * 50)
            logger.info("PHASE 2: PLAN")
            logger.info("=" * 50)
            plan = await self.planner.create_plan(analysis, user_request)
            logger.info(
                f"Plan: {len(plan.steps)} steps created"
            )

            # ═══════════════════════════════════════════
            # Phase 3: EXECUTE the plan
            # ═══════════════════════════════════════════
            logger.info("=" * 50)
            logger.info("PHASE 3: EXECUTE")
            logger.info("=" * 50)
            sections, execution_logs = await self.executor.execute_plan(
                plan, analysis, user_request
            )

            # ═══════════════════════════════════════════
            # Phase 4: REFLECT and self-check
            # ═══════════════════════════════════════════
            logger.info("=" * 50)
            logger.info("PHASE 4: REFLECT")
            logger.info("=" * 50)
            reflection = await self.reflector.review(
                user_request, analysis, plan, sections
            )

            # If reflection fails, attempt revision
            if not reflection.approved:
                logger.warning(
                    f"Reflection score {reflection.quality_score:.2f} "
                    f"below threshold {settings.reflection_threshold}. "
                    f"Revising..."
                )
                sections = await self.executor.revise_sections(
                    sections=sections,
                    issues=reflection.issues,
                    suggestions=reflection.suggestions,
                    user_request=user_request,
                )

                # Re-reflect after revision
                reflection = await self.reflector.review(
                    user_request, analysis, plan, sections
                )
                logger.info(
                    f"Post-revision score: {reflection.quality_score:.2f}"
                )

            # ═══════════════════════════════════════════
            # Phase 5: GENERATE the document
            # ═══════════════════════════════════════════
            logger.info("=" * 50)
            logger.info("PHASE 5: GENERATE DOCUMENT")
            logger.info("=" * 50)
            doc_path = await self.doc_builder.build(
                title=analysis.title,
                document_type=analysis.document_type,
                sections=sections,
                author="Autonomous AI Agent",
            )

            total_elapsed = time.perf_counter() - total_start

            # Extract just the filename for the URL
            import os
            doc_filename = os.path.basename(doc_path)

            logger.info(
                f"Request completed in {total_elapsed:.2f}s — "
                f"Document: {doc_filename}"
            )

            return AgentResponse(
                status="success",
                message=(
                    f"Successfully generated '{analysis.title}' "
                    f"({analysis.document_type.replace('_', ' ')}) "
                    f"with {len(sections)} sections in {total_elapsed:.1f}s. "
                    f"Quality score: {reflection.quality_score:.0%}"
                ),
                request_analysis=analysis,
                execution_plan=plan.steps,
                execution_log=execution_logs,
                reflection=reflection,
                document_url=f"/documents/{doc_filename}",
                document_filename=doc_filename,
                processing_time_seconds=round(total_elapsed, 2),
            )

        except Exception as e:
            total_elapsed = time.perf_counter() - total_start
            logger.error(f"Agent failed after {total_elapsed:.2f}s: {e}")

            return AgentResponse(
                status="error",
                message=f"Agent encountered an error: {str(e)}",
                processing_time_seconds=round(total_elapsed, 2),
            )

    @log_execution_time(logger)
    async def _analyze_request(self, user_request: str) -> RequestAnalysis:
        """
        Phase 1: Analyze the user's request.

        Determines document type, key topics, complexity, and
        any assumptions that need to be made.
        """
        messages = get_analysis_prompt(user_request)
        response = await self.llm.complete_json(messages, temperature=0.3)

        return RequestAnalysis(
            document_type=response.get("document_type", "business_report"),
            key_topics=response.get("key_topics", []),
            complexity=response.get("complexity", "medium"),
            assumptions=response.get("assumptions", []),
            title=response.get("title", "Business Document"),
        )
