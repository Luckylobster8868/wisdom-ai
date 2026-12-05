"""
WISDOM — Single-File & Snippet Code Generation Router
=====================================================
Exposes `/generate/file` and `/generate/code`.
Full multi-file project ZIP generation (`/generate/project`) is owned by
`backend/routers/generate.py`.
"""
from __future__ import annotations

import io
import json
import os
import re
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from backend.dependencies import require_api_auth
from backend.providers.openai_compat_service import generate_non_blocking
from monitoring.logger import get_logger

logger = get_logger("wisdom.router.codegen")
router = APIRouter(dependencies=[Depends(require_api_auth)])


class FileRequest(BaseModel):
    filename:    str = Field(..., min_length=1, max_length=255)
    content:     str


class CodeRequest(BaseModel):
    task:          str = Field(..., min_length=1, max_length=8000)
    language:      str = Field(default="python", max_length=64)
    include_tests: bool = True


def get_pipeline(request: Request):
    return request.app.state.pipeline


@router.post("/generate/file")
async def generate_file(body: FileRequest):
    """Download a single generated file."""
    safe_name = re.sub(r'[\r\n"\\/]+', "_", os.path.basename(body.filename.strip())) or "code.txt"
    content_bytes = body.content.encode("utf-8")
    return StreamingResponse(
        io.BytesIO(content_bytes),
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
        },
    )


@router.post("/generate/code")
async def generate_code(body: CodeRequest, request: Request):
    """
    Generate code for a specific task with explanation.
    """
    pipeline = get_pipeline(request)
    task = body.task
    language = body.language
    include_tests = body.include_tests

    prompt = f"""Write complete, production-quality {language} code for:

{task}

Include:
1. Main implementation with full error handling
2. Clear comments explaining key decisions
3. Example usage showing how to run it
{"4. Unit tests" if include_tests else ""}
5. Any necessary configuration

Write COMPLETE working code. No placeholders."""

    try:
        response = await generate_non_blocking(
            pipeline.router,
            prompt=prompt,
            task_type="coding",
            temperature=0.2,
            max_tokens=3000,
            system="",
            domain="coding",
        )
        return JSONResponse({"response": response, "language": language})
    except Exception as e:
        logger.error(f"Code generation error: {e}")
        raise HTTPException(status_code=500, detail="Code generation failed")
        return JSONResponse(status_code=500, content={"error": str(e)})
