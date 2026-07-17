"""
FastAPI application — the entry point and API layer.

Endpoints:
    POST /agent          — Submit a document generation request
    GET  /documents/{fn} — Download a generated document
    GET  /health         — Health check

The API validates inputs, delegates to the orchestrator,
and returns the full agent trace in the response.
"""

import os
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.models.requests import AgentRequest
from app.models.responses import AgentResponse
from app.agent.orchestrator import AgentOrchestrator
from app.config import settings
from app.utils.logger import setup_logger

logger = setup_logger(__name__, settings.log_level)

# Global orchestrator instance — initialized at startup
orchestrator: AgentOrchestrator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan — initialize resources on startup,
    clean up on shutdown.
    """
    global orchestrator

    logger.info("=" * 60)
    logger.info("AUTONOMOUS AI AGENT — Starting up")
    logger.info("=" * 60)

    # Ensure output directory exists
    settings.ensure_output_dir()

    # Initialize the agent orchestrator
    orchestrator = AgentOrchestrator()
    logger.info("Agent orchestrator ready")

    yield

    # Shutdown
    logger.info("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Autonomous AI Agent",
    description=(
        "An autonomous AI agent that understands natural language requests, "
        "creates its own execution plan, generates content, self-checks quality, "
        "and produces polished Microsoft Word documents."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware — allow all origins for demo purposes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────


@app.post(
    "/agent",
    response_model=AgentResponse,
    summary="Process a document generation request",
    description=(
        "Submit a natural language request. The agent will autonomously "
        "analyze it, create an execution plan, generate content, "
        "self-check quality, and produce a Word document."
    ),
)
async def process_request(request: AgentRequest) -> AgentResponse:
    """
    Main agent endpoint — the core of the application.

    Accepts a JSON body: {"request": "your natural language request"}
    Returns the full agent trace + download link for the document.
    """
    global orchestrator

    if orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized. Please wait for startup.",
        )

    logger.info(f"Received request: {request.request[:100]}...")

    # Process through the 5-phase pipeline
    response = await orchestrator.process(request.request)

    if response.status == "error":
        logger.error(f"Agent returned error: {response.message}")
        # Still return 200 with error status in body — the agent
        # processed the request, it just couldn't complete it
        return response

    logger.info(
        f"Request complete — Document: {response.document_filename}, "
        f"Time: {response.processing_time_seconds}s"
    )

    return response


@app.get(
    "/documents/{filename}",
    summary="Download a generated document",
    description="Download a previously generated Word document by filename.",
)
async def download_document(filename: str):
    """Serve a generated .docx file for download."""
    filepath = Path(settings.output_dir) / filename

    if not filepath.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Document '{filename}' not found.",
        )

    # Security: prevent path traversal
    import urllib.parse
    decoded = urllib.parse.unquote(filename)
    if ".." in decoded or "/" in decoded or "\\" in decoded:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    return FileResponse(
        path=str(filepath),
        filename=filename,
        media_type=(
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document"
        ),
    )


@app.get(
    "/health",
    summary="Health check",
    description="Check if the agent is running and ready.",
)
async def health_check():
    """Simple health check endpoint."""
    return {
        "status": "healthy",
        "agent_ready": orchestrator is not None,
        "model": settings.gemini_model,
        "output_dir": settings.output_dir,
    }
