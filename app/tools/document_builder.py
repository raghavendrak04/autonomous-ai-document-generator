"""
Document builder — creates professional Word (.docx) documents.

Uses python-docx to programmatically build documents with:
- Title pages
- Styled headings (H1, H2, H3)
- Professional paragraphs with proper spacing
- Tables with header styling
- Bullet and numbered lists
- Page breaks between major sections

This is the final step of the agent pipeline — it takes all the
generated content and assembles it into a polished document.
"""

import os
from pathlib import Path
from datetime import datetime
from typing import Optional

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT

from app.models.responses import SectionContent
from app.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__, settings.log_level)


class DocumentBuilder:
    """
    Builds professional Word documents from structured content.

    The builder receives a list of SectionContent objects and
    assembles them into a formatted .docx file with consistent
    styling throughout.
    """

    def __init__(self):
        self.output_dir = settings.ensure_output_dir()

    async def build(
        self,
        title: str,
        document_type: str,
        sections: list[SectionContent],
        author: str = "AI Agent",
    ) -> str:
        """
        Build a complete Word document from sections.

        Args:
            title: Document title
            document_type: Type of document (for subtitle)
            sections: List of SectionContent objects to include
            author: Author name for metadata

        Returns:
            Absolute file path to the generated .docx
        """
        logger.info(f"Building document: '{title}' with {len(sections)} sections")

        doc = Document()

        # Configure default style
        self._configure_styles(doc)

        # Add title page
        self._add_title_page(doc, title, document_type, author)

        # Add each section
        for i, section in enumerate(sections):
            if i > 0:
                # Page break between major sections (optional, looks cleaner)
                if i % 3 == 0:
                    doc.add_page_break()

            self._add_section(doc, section)

        # Save the document
        filename = self._generate_filename(title)
        filepath = self.output_dir / filename
        doc.save(str(filepath))

        logger.info(f"Document saved: {filepath}")
        return str(filepath)

    def _configure_styles(self, doc: Document) -> None:
        """Configure default document styles for professional appearance."""
        style = doc.styles["Normal"]
        font = style.font
        font.name = "Calibri"
        font.size = Pt(11)
        font.color.rgb = RGBColor(0x33, 0x33, 0x33)

        # Adjust paragraph spacing
        paragraph_format = style.paragraph_format
        paragraph_format.space_after = Pt(6)
        paragraph_format.line_spacing = 1.15

        # Configure heading styles
        for level in range(1, 4):
            heading_style_name = f"Heading {level}"
            if heading_style_name in doc.styles:
                heading_style = doc.styles[heading_style_name]
                heading_font = heading_style.font
                heading_font.name = "Calibri"
                heading_font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)

                if level == 1:
                    heading_font.size = Pt(20)
                    heading_font.bold = True
                elif level == 2:
                    heading_font.size = Pt(16)
                    heading_font.bold = True
                elif level == 3:
                    heading_font.size = Pt(13)
                    heading_font.bold = True

    def _add_title_page(
        self,
        doc: Document,
        title: str,
        document_type: str,
        author: str,
    ) -> None:
        """Add a professional title page."""
        # Add spacing at top
        for _ in range(4):
            doc.add_paragraph("")

        # Document title
        title_para = doc.add_paragraph()
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title_para.add_run(title)
        run.font.size = Pt(28)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)
        run.font.name = "Calibri"

        # Subtitle (document type)
        subtitle_para = doc.add_paragraph()
        subtitle_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = subtitle_para.add_run(document_type.replace("_", " ").title())
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        run.font.name = "Calibri"

        # Divider line
        divider_para = doc.add_paragraph()
        divider_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = divider_para.add_run("─" * 40)
        run.font.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)

        # Metadata
        date_str = datetime.now().strftime("%B %d, %Y")
        meta_para = doc.add_paragraph()
        meta_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = meta_para.add_run(f"Prepared by: {author}\nDate: {date_str}")
        run.font.size = Pt(12)
        run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
        run.font.name = "Calibri"

        # Add a confidential notice
        doc.add_paragraph("")
        notice_para = doc.add_paragraph()
        notice_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = notice_para.add_run("CONFIDENTIAL — For Internal Use Only")
        run.font.size = Pt(10)
        run.font.italic = True
        run.font.color.rgb = RGBColor(0xAA, 0xAA, 0xAA)

        # Page break after title page
        doc.add_page_break()

    def _add_section(self, doc: Document, section: SectionContent) -> None:
        """Add a content section to the document."""
        # Section heading
        doc.add_heading(section.section_title, level=1)

        # Main text content
        if section.text_content:
            self._add_formatted_text(doc, section.text_content)

        # Table data
        if section.table_data and len(section.table_data) > 1:
            self._add_table(doc, section.table_data)

        # Subsections
        if section.subsections:
            for sub in section.subsections:
                if isinstance(sub, dict):
                    sub_title = sub.get("title", "")
                    sub_content = sub.get("content", "")
                    if sub_title:
                        doc.add_heading(sub_title, level=2)
                    if sub_content:
                        self._add_formatted_text(doc, sub_content)

        # Add spacing after section
        doc.add_paragraph("")

    def _add_formatted_text(self, doc: Document, text: str) -> None:
        """
        Add text content with basic formatting support.

        Handles:
        - Regular paragraphs (separated by double newlines)
        - Bullet points (lines starting with • or - or *)
        - Numbered lists (lines starting with digits)
        """
        paragraphs = text.split("\n")

        for line in paragraphs:
            line = line.strip()
            if not line:
                continue

            # Bullet point detection
            if line.startswith(("• ", "- ", "* ")):
                bullet_text = line[2:].strip()
                para = doc.add_paragraph(bullet_text, style="List Bullet")
            # Numbered list detection
            elif len(line) > 2 and line[0].isdigit() and line[1] in (".", ")"):
                num_text = line[2:].strip()
                para = doc.add_paragraph(num_text, style="List Number")
            else:
                para = doc.add_paragraph(line)

    def _add_table(self, doc: Document, table_data: list[list[str]]) -> None:
        """
        Add a formatted table to the document.

        First row is treated as the header row with special styling.
        """
        if not table_data or len(table_data) < 2:
            return

        headers = table_data[0]
        rows = table_data[1:]

        # Create table
        table = doc.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        # Style header row
        header_cells = table.rows[0].cells
        for i, header_text in enumerate(headers):
            cell = header_cells[i]
            cell.text = ""
            para = cell.paragraphs[0]
            run = para.add_run(str(header_text))
            run.bold = True
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            run.font.name = "Calibri"
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER

            # Header background color
            from docx.oxml.ns import qn
            shading = cell._element.get_or_add_tcPr()
            shading_elem = shading.makeelement(
                qn("w:shd"),
                {
                    qn("w:val"): "clear",
                    qn("w:color"): "auto",
                    qn("w:fill"): "1A3C6E",
                },
            )
            shading.append(shading_elem)

        # Add data rows
        for row_data in rows:
            row_cells = table.add_row().cells
            for i, cell_text in enumerate(row_data):
                if i < len(row_cells):
                    row_cells[i].text = str(cell_text)
                    # Style data cells
                    for para in row_cells[i].paragraphs:
                        for run in para.runs:
                            run.font.size = Pt(10)
                            run.font.name = "Calibri"

        # Add spacing after table
        doc.add_paragraph("")

    def _generate_filename(self, title: str) -> str:
        """Generate a safe filename from the document title."""
        # Clean the title for use as filename
        safe_title = "".join(
            c if c.isalnum() or c in (" ", "-", "_") else ""
            for c in title
        )
        safe_title = safe_title.strip().replace(" ", "_")[:50]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{safe_title}_{timestamp}.docx"
