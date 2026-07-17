"""
Task executor — Phase 3 of the agent pipeline.

The executor takes the plan from the planner and runs each step
sequentially. For each step it:
1. Determines which tool to use
2. Calls the tool with appropriate context
3. Records the result
4. Passes context to the next step

This sequential execution with context passing is what makes the
document coherent — each section knows what came before it.
"""

import time
from typing import Optional

from app.llm.base import BaseLLMClient
from app.tools.content_writer import ContentWriter
from app.tools.data_generator import DataGenerator
from app.models.responses import (
    TaskPlan,
    TaskStep,
    StepStatus,
    SectionContent,
    ExecutionLog,
    RequestAnalysis,
)
from app.config import settings
from app.utils.logger import setup_logger, log_execution_time

logger = setup_logger(__name__, settings.log_level)


class TaskExecutor:
    """
    Executes the agent's plan step by step.

    Each step produces a SectionContent object that becomes part
    of the final document. Previous sections are passed as context
    to maintain coherence.
    """

    def __init__(self, llm_client: BaseLLMClient):
        self.llm = llm_client
        self.content_writer = ContentWriter(llm_client)
        self.data_generator = DataGenerator(llm_client)

    @log_execution_time(logger)
    async def execute_plan(
        self,
        plan: TaskPlan,
        analysis: RequestAnalysis,
        user_request: str,
    ) -> tuple[list[SectionContent], list[ExecutionLog]]:
        """
        Execute all steps in the plan sequentially.

        Args:
            plan: The execution plan from the planner
            analysis: Request analysis for context
            user_request: Original user request

        Returns:
            Tuple of (list of generated sections, list of execution logs)
        """
        sections: list[SectionContent] = []
        logs: list[ExecutionLog] = []
        previous_section_summaries: list[str] = []

        logger.info(f"Executing plan with {len(plan.steps)} steps")

        for step in plan.steps:
            step.status = StepStatus.IN_PROGRESS
            step_start = time.perf_counter()

            try:
                # Execute the step using the appropriate tool
                section = await self._execute_step(
                    step=step,
                    analysis=analysis,
                    user_request=user_request,
                    previous_sections=previous_section_summaries,
                )

                step.status = StepStatus.COMPLETED
                sections.append(section)

                # Build context for next step
                summary = f"[{section.section_title}]: {section.text_content[:200]}"
                previous_section_summaries.append(summary)

                output_summary = (
                    f"Generated {section.content_type} section: "
                    f"{section.section_title} "
                    f"({len(section.text_content)} chars)"
                )

            except Exception as e:
                logger.error(f"Step {step.step_number} failed: {e}")
                step.status = StepStatus.FAILED
                output_summary = f"FAILED: {str(e)}"

                # Create a fallback section so the document isn't missing parts
                section = SectionContent(
                    section_title=step.section_title,
                    content_type="paragraph",
                    text_content=f"[Content generation failed for this section: {str(e)}]",
                )
                sections.append(section)

            elapsed = time.perf_counter() - step_start

            logs.append(
                ExecutionLog(
                    step_number=step.step_number,
                    description=step.description,
                    status=step.status,
                    tool_used=step.tool,
                    output_summary=output_summary,
                    duration_seconds=round(elapsed, 2),
                )
            )

            logger.info(
                f"Step {step.step_number}/{len(plan.steps)} "
                f"[{step.status.value}] — {elapsed:.2f}s"
            )

        completed = sum(1 for l in logs if l.status == StepStatus.COMPLETED)
        logger.info(
            f"Execution complete: {completed}/{len(plan.steps)} steps succeeded"
        )

        return sections, logs

    async def _execute_step(
        self,
        step: TaskStep,
        analysis: RequestAnalysis,
        user_request: str,
        previous_sections: list[str],
    ) -> SectionContent:
        """
        Execute a single step using the specified tool.

        Routes to content_writer or data_generator based on
        the tool specified in the plan.
        """
        if step.tool == "data_generator":
            return await self.data_generator.generate_data(
                section_title=step.section_title,
                step_description=step.description,
                document_type=analysis.document_type,
                document_title=analysis.title,
                key_topics=analysis.key_topics,
                user_request=user_request,
            )
        else:
            # Default to content_writer
            return await self.content_writer.write_section(
                section_title=step.section_title,
                step_description=step.description,
                document_type=analysis.document_type,
                document_title=analysis.title,
                key_topics=analysis.key_topics,
                previous_sections=previous_sections,
                user_request=user_request,
            )

    async def revise_sections(
        self,
        sections: list[SectionContent],
        issues: list[str],
        suggestions: list[str],
        user_request: str,
    ) -> list[SectionContent]:
        """
        Revise sections based on reflection feedback.

        Called when the reflector determines quality is below threshold.
        Currently revises all sections by regenerating them with
        the issues and suggestions as additional context.
        """
        from app.agent.prompts import get_revision_prompt

        logger.info(f"Revising sections based on {len(issues)} issues")

        revised = []
        for section in sections:
            try:
                messages = get_revision_prompt(
                    section_title=section.section_title,
                    original_content=section.text_content,
                    issues=issues,
                    suggestions=suggestions,
                    user_request=user_request,
                )

                response = await self.llm.complete_json(messages, temperature=0.5)

                revised_section = SectionContent(
                    section_title=response.get("section_title", section.section_title),
                    content_type=response.get("content_type", section.content_type),
                    text_content=response.get("text_content", section.text_content),
                    table_data=section.table_data,  # Keep original table data
                    subsections=response.get("subsections", section.subsections),
                )
                revised.append(revised_section)

            except Exception as e:
                logger.warning(
                    f"Revision failed for '{section.section_title}': {e}. "
                    f"Keeping original."
                )
                revised.append(section)

        return revised
