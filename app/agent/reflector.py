"""
Reflector — Phase 4 of the agent pipeline (Engineering Improvement).

This is the KEY engineering improvement: Reflection/Self-Check.

After all sections are generated, the reflector:
1. Reviews ALL content against the original user request
2. Scores quality on a 0.0-1.0 scale
3. Identifies specific issues and strengths
4. Decides whether to approve or request revision

This creates a self-correcting loop — the agent doesn't just generate
content, it validates its own work against quality criteria.
"""

from app.llm.base import BaseLLMClient
from app.agent.prompts import get_reflection_prompt
from app.models.responses import (
    ReflectionResult,
    TaskPlan,
    SectionContent,
    RequestAnalysis,
)
from app.config import settings
from app.utils.logger import setup_logger, log_execution_time

logger = setup_logger(__name__, settings.log_level)


class Reflector:
    """
    Quality assurance reviewer for the agent's output.

    Uses the LLM as a "critic" to evaluate generated content.
    This is separate from the content generation — the reflector
    uses a different prompt that focuses on evaluation, not creation.
    """

    def __init__(self, llm_client: BaseLLMClient):
        self.llm = llm_client
        self.threshold = settings.reflection_threshold

    @log_execution_time(logger)
    async def review(
        self,
        user_request: str,
        analysis: RequestAnalysis,
        plan: TaskPlan,
        sections: list[SectionContent],
    ) -> ReflectionResult:
        """
        Review all generated content against the original request.

        Args:
            user_request: The original user request
            analysis: How the request was analyzed
            plan: The execution plan that was followed
            sections: All generated section content

        Returns:
            ReflectionResult with quality score, issues, and approval status
        """
        logger.info("Starting reflection/self-check phase")

        # Build summaries for the reflector
        plan_summary = self._build_plan_summary(plan)
        sections_summary = self._build_sections_summary(sections)

        messages = get_reflection_prompt(
            user_request=user_request,
            document_type=analysis.document_type,
            document_title=analysis.title,
            plan_summary=plan_summary,
            sections_summary=sections_summary,
        )

        response = await self.llm.complete_json(messages, temperature=0.3)

        # Parse the reflection result
        result = self._parse_reflection(response)

        logger.info(
            f"Reflection complete — Score: {result.quality_score:.2f}, "
            f"Approved: {result.approved}, "
            f"Issues: {len(result.issues)}, "
            f"Strengths: {len(result.strengths)}"
        )

        return result

    def _build_plan_summary(self, plan: TaskPlan) -> str:
        """Create a readable summary of the execution plan."""
        lines = [f"Plan ({len(plan.steps)} steps):"]
        for step in plan.steps:
            lines.append(
                f"  {step.step_number}. [{step.tool}] {step.description} "
                f"→ {step.section_title}"
            )
        lines.append(f"Reasoning: {plan.reasoning}")
        return "\n".join(lines)

    def _build_sections_summary(self, sections: list[SectionContent]) -> str:
        """Create a readable summary of all generated content."""
        parts = []
        for section in sections:
            part = f"## {section.section_title}\n"
            if section.text_content:
                # Include content, but truncate very long sections
                content = section.text_content[:500]
                if len(section.text_content) > 500:
                    content += "... [truncated]"
                part += content + "\n"
            if section.table_data:
                part += f"[Table with {len(section.table_data) - 1} rows]\n"
            parts.append(part)
        return "\n---\n".join(parts)

    def _parse_reflection(self, response: dict) -> ReflectionResult:
        """
        Parse and validate the reflection response.

        Ensures score is within bounds and approval is consistent.
        """
        quality_score = float(response.get("quality_score", 0.5))

        # Clamp score to valid range
        quality_score = max(0.0, min(1.0, quality_score))

        # Determine approval based on threshold
        approved = quality_score >= self.threshold

        return ReflectionResult(
            quality_score=quality_score,
            strengths=response.get("strengths", []),
            issues=response.get("issues", []),
            suggestions=response.get("suggestions", []),
            approved=approved,
        )
