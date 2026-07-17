# Autonomous AI Agent — Document Generator

An autonomous AI agent that understands natural language requests, creates its own execution plan, generates content with self-quality-checks, and produces polished Microsoft Word documents.

## Architecture

```
User Request → ANALYZE → PLAN → EXECUTE → REFLECT → GENERATE → .docx
```

**5-Phase Pipeline:**
1. **Analyze** — Determine document type, topics, complexity
2. **Plan** — Create a step-by-step TODO list
3. **Execute** — Run each step using content_writer or data_generator tools
4. **Reflect** — Self-check quality against the original request (Engineering Improvement)
5. **Generate** — Build a formatted Word document

## Engineering Improvement: Multi-Step Planning + Reflection

The agent implements **multi-step planning** combined with **reflection/self-check**:

- **Planning**: The agent decomposes every request into a structured task list before executing anything. This gives transparency and prevents unfocused content generation.
- **Reflection**: After executing all steps, a dedicated review phase scores the output (0-1) against the original request. If the score falls below 0.7, the agent revises and re-reviews.

This combination creates a self-correcting loop that catches completeness gaps, incoherence, and quality issues.

## Quick Start

### 1. Setup
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 2. Run the Server
```bash
uvicorn app.main:app --reload
```

### 3. Test It
```bash
# Standard request
curl -X POST http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d "{\"request\": \"Create a project proposal for developing a mobile banking application for a regional bank. Include project scope, timeline, budget estimate, and team structure.\"}"

# Complex/ambiguous request
curl -X POST http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d "{\"request\": \"We had a meeting about Q3 performance but nobody took notes. The sales team hit 120%% of target but customer complaints doubled. Marketing wants more budget but engineering says we need to fix the platform first. Create something useful from this.\"}"
```

### 4. Download Document
```bash
# Use the document_url from the response
curl -O http://localhost:8000/documents/{filename}
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/agent` | Process a document generation request |
| `GET` | `/documents/{filename}` | Download a generated .docx file |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Swagger UI (auto-generated) |

## Tech Stack

- **FastAPI** — Async API framework
- **Google Gemini** (gemini-2.0-flash) — LLM for reasoning and content generation
- **python-docx** — Word document generation
- **Pydantic** — Data validation and serialization

## Running Tests
```bash
pytest tests/ -v
```

## Project Structure
```
app/
├── main.py              # FastAPI app & routes
├── config.py            # Settings & environment
├── models/              # Pydantic request/response models
├── agent/               # Core agent logic
│   ├── orchestrator.py  # 5-phase pipeline controller
│   ├── planner.py       # Task decomposition
│   ├── executor.py      # Step-by-step execution
│   ├── reflector.py     # Quality self-check
│   └── prompts.py       # LLM prompt templates
├── llm/                 # LLM integration layer
│   ├── gemini_client.py # Gemini API client
│   └── fallback.py      # Retry & error recovery
└── tools/               # Agent tools
    ├── document_builder.py  # .docx generation
    ├── content_writer.py    # Section content via LLM
    └── data_generator.py    # Mock data via LLM
```
