"""
Data generator tool — creates structured data (tables, metrics) via LLM.

Used for sections that need tabular data: timelines, budgets, team
structures, KPI tables, etc. The LLM generates realistic mock data
that makes the document look professional.
"""

from app.llm.base import BaseLLMClient
from app.agent.prompts import get_data_generation_prompt
from app.models.responses import SectionContent
from app.utils.logger import setup_logger
from app.config import settings

logger = setup_logger(__name__, settings.log_level)


class DataGenerator:
    """
    Generates structured data (tables, metrics) for document sections.

    The LLM produces realistic mock data formatted as table rows,
    which the document builder renders as styled Word tables.
    """

    def __init__(self, llm_client: BaseLLMClient):
        self.llm = llm_client

    async def generate_data(
        self,
        section_title: str,
        step_description: str,
        document_type: str,
        document_title: str,
        key_topics: list[str],
        user_request: str,
    ) -> SectionContent:
        """
        Generate table data for a document section.

        Args:
            section_title: Heading for this section
            step_description: What the planner expects this section to contain
            document_type: Type of document being built
            document_title: Full document title
            key_topics: Main topics from the analysis
            user_request: The original user request

        Returns:
            SectionContent with table_data populated
        """
        logger.info(f"Generating data for section: {section_title}")

        messages = get_data_generation_prompt(
            section_title=section_title,
            step_description=step_description,
            document_type=document_type,
            document_title=document_title,
            key_topics=key_topics,
            user_request=user_request,
        )

        response = await self.llm.complete_json(messages, temperature=0.5)

        # Ensure table_data is properly formatted
        table_data = response.get("table_data", [])
        if table_data and isinstance(table_data, list):
            # Ensure all rows are lists of strings
            table_data = [
                [str(cell) for cell in row]
                for row in table_data
            ]

        section = SectionContent(
            section_title=response.get("section_title", section_title),
            content_type="table",
            text_content=response.get("text_content", ""),
            table_data=table_data if len(table_data) >= 2 else None,
            subsections=response.get("subsections"),
        )

        rows = len(table_data) - 1 if table_data else 0
        logger.info(
            f"Data for '{section_title}' generated — "
            f"{rows} data rows"
        )

        return section
