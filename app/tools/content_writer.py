"""
Content writer tool — generates section content via the LLM.

This tool is called by the executor for each "content_writer" step
in the plan. It sends the appropriate prompt to the LLM and parses
the response into a SectionContent object.
"""

from app.llm.base import BaseLLMClient
from app.agent.prompts import get_content_writing_prompt
from app.models.responses import SectionContent
from app.utils.logger import setup_logger
from app.config import settings

logger = setup_logger(__name__, settings.log_level)


class ContentWriter:
    """
    Generates document section content using the LLM.

    Each call produces one section of the document. Previous sections
    are passed as context to maintain coherence across the document.
    """

    def __init__(self, llm_client: BaseLLMClient):
        self.llm = llm_client

    async def write_section(
        self,
        section_title: str,
        step_description: str,
        document_type: str,
        document_title: str,
        key_topics: list[str],
        previous_sections: list[str],
        user_request: str,
    ) -> SectionContent:
        """
        Generate content for a single document section.

        Args:
            section_title: Heading for this section
            step_description: What the planner expects this section to contain
            document_type: Type of document being built
            document_title: Full document title
            key_topics: Main topics from the analysis
            previous_sections: Summaries of already-written sections (for context)
            user_request: The original user request

        Returns:
            SectionContent with generated text, formatted for the document builder
        """
        logger.info(f"Writing section: {section_title}")

        messages = get_content_writing_prompt(
            section_title=section_title,
            step_description=step_description,
            document_type=document_type,
            document_title=document_title,
            key_topics=key_topics,
            previous_sections=previous_sections,
            user_request=user_request,
        )

        response = await self.llm.complete_json(messages, temperature=0.7)

        section = SectionContent(
            section_title=response.get("section_title", section_title),
            content_type=response.get("content_type", "paragraph"),
            text_content=response.get("text_content", ""),
            table_data=response.get("table_data"),
            subsections=response.get("subsections"),
        )

        logger.info(
            f"Section '{section_title}' written — "
            f"{len(section.text_content)} chars, "
            f"type: {section.content_type}"
        )

        return section
