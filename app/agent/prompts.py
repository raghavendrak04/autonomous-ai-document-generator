"""
Centralized prompt templates for the autonomous agent.

All LLM instructions live here — never inline strings in business logic.
This makes prompts easy to tune, test, and version-control.

Each prompt is a function that returns a list of messages in the format:
[{"role": "system"|"user", "content": "..."}]
"""


def get_analysis_prompt(user_request: str) -> list[dict[str, str]]:
    """
    Phase 1: Analyze the user's request.

    The LLM determines:
    - What type of document is being requested
    - Key topics and entities
    - How complex the request is
    - What assumptions need to be made
    """
    return [
        {
            "role": "system",
            "content": (
                "You are a document analysis expert. Analyze the user's request and determine "
                "what type of business document they need.\n\n"
                "You MUST respond with a JSON object containing these exact fields:\n"
                "{\n"
                '  "document_type": "string — one of: project_proposal, meeting_minutes, '
                "business_report, technical_design, sop, product_specification, project_plan, "
                'executive_summary, action_plan, strategic_plan",\n'
                '  "key_topics": ["list of main topics/subjects in the request"],\n'
                '  "complexity": "simple | medium | complex",\n'
                '  "assumptions": ["list of assumptions you made, especially for vague/ambiguous requests"],\n'
                '  "title": "suggested document title"\n'
                "}\n\n"
                "Rules:\n"
                "- If the request is vague (e.g., 'create something useful'), YOU decide the best "
                "document type and explain your reasoning in assumptions.\n"
                "- If information is missing, make reasonable professional assumptions and list them.\n"
                "- If there are conflicting requirements, note them in assumptions.\n"
                "- complexity is 'simple' for clear requests with 1-3 sections, 'medium' for "
                "4-6 sections, 'complex' for ambiguous/multi-faceted requests."
            ),
        },
        {
            "role": "user",
            "content": f"Analyze this request and respond with JSON:\n\n{user_request}",
        },
    ]


def get_planning_prompt(
    user_request: str,
    document_type: str,
    key_topics: list[str],
    complexity: str,
    assumptions: list[str],
    title: str,
) -> list[dict[str, str]]:
    """
    Phase 2: Create a step-by-step execution plan.

    The LLM creates a TODO list with specific tasks, tools, and ordering.
    """
    topics_str = ", ".join(key_topics)
    assumptions_str = "\n".join(f"  - {a}" for a in assumptions) if assumptions else "  None"

    return [
        {
            "role": "system",
            "content": (
                "You are a project planning expert. Create a detailed execution plan "
                "to generate a business document.\n\n"
                "You MUST respond with a JSON object containing:\n"
                "{\n"
                '  "steps": [\n'
                "    {\n"
                '      "step_number": 1,\n'
                '      "description": "what this step does",\n'
                '      "tool": "content_writer OR data_generator",\n'
                '      "section_title": "title for this document section"\n'
                "    }\n"
                "  ],\n"
                '  "estimated_sections": number,\n'
                '  "reasoning": "why you chose this plan structure"\n'
                "}\n\n"
                "Rules:\n"
                "- Use 'content_writer' for text sections (summaries, descriptions, analyses)\n"
                "- Use 'data_generator' for sections with tables, metrics, or structured data\n"
                "- Order steps logically (executive summary first, conclusions last)\n"
                "- Include 4-8 steps for a comprehensive document\n"
                "- Each step creates exactly ONE document section\n"
                "- Make step descriptions specific to the content needed"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Create an execution plan for this document:\n\n"
                f"Document Type: {document_type}\n"
                f"Title: {title}\n"
                f"Key Topics: {topics_str}\n"
                f"Complexity: {complexity}\n"
                f"Assumptions Made:\n{assumptions_str}\n\n"
                f"Original Request: {user_request}"
            ),
        },
    ]


def get_content_writing_prompt(
    section_title: str,
    step_description: str,
    document_type: str,
    document_title: str,
    key_topics: list[str],
    previous_sections: list[str],
    user_request: str,
) -> list[dict[str, str]]:
    """
    Phase 3: Write content for a specific document section.

    The LLM generates professional text for one section at a time,
    with context from previous sections to maintain coherence.
    """
    prev_context = ""
    if previous_sections:
        prev_context = (
            "Previously written sections (for context and coherence):\n"
            + "\n---\n".join(previous_sections[-3:])  # Last 3 sections for context
            + "\n\n"
        )

    return [
        {
            "role": "system",
            "content": (
                "You are a professional business document writer. Write content for ONE "
                "specific section of a document.\n\n"
                "You MUST respond with a JSON object containing:\n"
                "{\n"
                '  "section_title": "the section heading",\n'
                '  "content_type": "paragraph",\n'
                '  "text_content": "the full section content with proper formatting",\n'
                '  "subsections": [\n'
                "    {\n"
                '      "title": "subsection heading (optional)",\n'
                '      "content": "subsection text"\n'
                "    }\n"
                "  ]\n"
                "}\n\n"
                "Rules:\n"
                "- Write professional, polished business content\n"
                "- Use specific details and mock data where appropriate\n"
                "- Content should be 150-400 words per section\n"
                "- Maintain consistency with previously written sections\n"
                "- Use bullet points where they improve readability (format as '• item')\n"
                "- Include specific numbers, dates, and names to make it realistic\n"
                "- subsections is optional — use it for sections with natural sub-divisions"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{prev_context}"
                f"Document: {document_title} ({document_type})\n"
                f"Section to write: {section_title}\n"
                f"Task: {step_description}\n"
                f"Key topics: {', '.join(key_topics)}\n\n"
                f"Original request: {user_request}\n\n"
                f"Write this section now. Respond with JSON."
            ),
        },
    ]


def get_data_generation_prompt(
    section_title: str,
    step_description: str,
    document_type: str,
    document_title: str,
    key_topics: list[str],
    user_request: str,
) -> list[dict[str, str]]:
    """
    Phase 3 (alternate): Generate structured data for table sections.

    The LLM creates realistic mock data — timelines, budgets, metrics, etc.
    """
    return [
        {
            "role": "system",
            "content": (
                "You are a data generation expert. Create realistic mock data for a "
                "business document section that requires a table or structured data.\n\n"
                "You MUST respond with a JSON object containing:\n"
                "{\n"
                '  "section_title": "the section heading",\n'
                '  "content_type": "table",\n'
                '  "text_content": "brief introductory paragraph before the table",\n'
                '  "table_data": [\n'
                '    ["Column1", "Column2", "Column3"],\n'
                '    ["row1_val1", "row1_val2", "row1_val3"],\n'
                '    ["row2_val1", "row2_val2", "row2_val3"]\n'
                "  ]\n"
                "}\n\n"
                "Rules:\n"
                "- First row of table_data is ALWAYS the header row\n"
                "- Generate 4-8 data rows for realistic-looking tables\n"
                "- Use realistic numbers, dates, and names\n"
                "- Include a brief intro paragraph in text_content\n"
                "- For budgets: use dollar amounts with commas\n"
                "- For timelines: use specific dates (Q1 2026, etc.)\n"
                "- For teams: use realistic role titles"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Document: {document_title} ({document_type})\n"
                f"Section: {section_title}\n"
                f"Task: {step_description}\n"
                f"Key topics: {', '.join(key_topics)}\n\n"
                f"Original request: {user_request}\n\n"
                f"Generate table data for this section. Respond with JSON."
            ),
        },
    ]


def get_reflection_prompt(
    user_request: str,
    document_type: str,
    document_title: str,
    plan_summary: str,
    sections_summary: str,
) -> list[dict[str, str]]:
    """
    Phase 4: Self-check and quality review.

    The LLM acts as a critic — reviewing all generated content against
    the original request. This is the key engineering improvement.
    """
    return [
        {
            "role": "system",
            "content": (
                "You are a quality assurance reviewer for business documents. "
                "Your job is to critically evaluate the generated document content "
                "against the original request.\n\n"
                "You MUST respond with a JSON object containing:\n"
                "{\n"
                '  "quality_score": float between 0.0 and 1.0,\n'
                '  "strengths": ["list of things done well"],\n'
                '  "issues": ["list of problems found"],\n'
                '  "suggestions": ["specific improvements to make"],\n'
                '  "approved": true/false\n'
                "}\n\n"
                "Scoring Guide:\n"
                "- 0.9-1.0: Excellent — comprehensive, professional, fully addresses request\n"
                "- 0.7-0.89: Good — addresses most requirements, minor gaps\n"
                "- 0.5-0.69: Needs improvement — missing sections or lacks depth\n"
                "- Below 0.5: Poor — major issues, doesn't address the request\n\n"
                "Review Criteria:\n"
                "1. COMPLETENESS: Does it cover all topics from the request?\n"
                "2. COHERENCE: Do sections flow logically and avoid contradictions?\n"
                "3. PROFESSIONALISM: Is the tone appropriate for a business document?\n"
                "4. SPECIFICITY: Does it include concrete details, not vague generalities?\n"
                "5. STRUCTURE: Is it well-organized with clear sections?\n\n"
                "Set 'approved' to true if quality_score >= 0.7, false otherwise."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Review this generated document content:\n\n"
                f"ORIGINAL REQUEST: {user_request}\n\n"
                f"DOCUMENT TYPE: {document_type}\n"
                f"DOCUMENT TITLE: {document_title}\n\n"
                f"EXECUTION PLAN:\n{plan_summary}\n\n"
                f"GENERATED CONTENT:\n{sections_summary}\n\n"
                f"Critically review and score this content. Respond with JSON."
            ),
        },
    ]


def get_revision_prompt(
    section_title: str,
    original_content: str,
    issues: list[str],
    suggestions: list[str],
    user_request: str,
) -> list[dict[str, str]]:
    """
    Phase 4b: Revise a section based on reflection feedback.

    Used when the reflection score is below threshold — fixes specific issues.
    """
    issues_str = "\n".join(f"  - {i}" for i in issues)
    suggestions_str = "\n".join(f"  - {s}" for s in suggestions)

    return [
        {
            "role": "system",
            "content": (
                "You are a document revision expert. Improve a specific section "
                "based on quality review feedback.\n\n"
                "You MUST respond with a JSON object containing:\n"
                "{\n"
                '  "section_title": "the section heading",\n'
                '  "content_type": "paragraph",\n'
                '  "text_content": "the IMPROVED full section content"\n'
                "}\n\n"
                "Rules:\n"
                "- Address ALL listed issues\n"
                "- Incorporate the suggestions\n"
                "- Keep the same general structure but improve quality\n"
                "- Add more specific details where the review said content was vague"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Revise this section:\n\n"
                f"Section: {section_title}\n"
                f"Original Content:\n{original_content}\n\n"
                f"Issues Found:\n{issues_str}\n\n"
                f"Suggestions:\n{suggestions_str}\n\n"
                f"Original Request: {user_request}\n\n"
                f"Respond with the improved section as JSON."
            ),
        },
    ]
