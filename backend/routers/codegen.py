"""
WISDOM — Project & Code Generation Router
Generates complete project folders as downloadable ZIP files.
"""
from __future__ import annotations

import io
import json
import zipfile
import tempfile
import os
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from backend.config import cfg
from monitoring.logger import get_logger

logger = get_logger("wisdom.router.codegen")
router = APIRouter()


class ProjectRequest(BaseModel):
    description: str
    language:    str   = "python"
    project_name: str  = "wisdom_project"
    user_id:     str   = "web-user"


class FileRequest(BaseModel):
    filename:    str
    content:     str


def get_pipeline(request: Request):
    return request.app.state.pipeline


@router.post("/generate/project")
async def generate_project(body: ProjectRequest, request: Request):
    """
    Generate a complete project folder structure with code files.
    Returns a ZIP file for download.
    """
    pipeline = get_pipeline(request)

    prompt = f"""You are a senior software engineer. Generate a COMPLETE, PRODUCTION-QUALITY project.

PROJECT NAME: {body.project_name}
LANGUAGE: {body.language}
DESCRIPTION: {body.description}

Respond ONLY with valid JSON — no markdown, no explanation, just the JSON object:
{{
  "project_name": "{body.project_name}",
  "description": "what this project does",
  "files": [
    {{
      "path": "src/main.py",
      "content": "# complete file content - every line written out"
    }}
  ],
  "setup_instructions": "step by step how to install and run",
  "dependencies": ["all", "required", "packages"]
}}

MANDATORY REQUIREMENTS — follow all of these:
1. EVERY file must have COMPLETE code — no "# TODO", no "...", no placeholders
2. Main application file must be at least 100 lines with full implementation
3. Include ALL of these files minimum:
   - Main application code (fully implemented)
   - Configuration file (settings, env vars)
   - README.md (detailed: install, usage, API docs if applicable, examples)
   - .gitignore
   - requirements.txt or package.json (with real version numbers)
   - At least 2-3 core module files with full implementations
   - Test file with real test cases
4. Code must handle errors with try/except or try/catch
5. Add docstrings/comments explaining every function and class
6. If it's a web app: include routes, models, middleware
7. If it's a CLI tool: include argument parsing, help text
8. If it's an API: include all endpoints, request/response models, error codes
9. Use best practices for the language chosen
10. Database connections must be real (not fake/mock)
11. Include example .env file with all environment variables explained
12. Minimum 8 files, aim for 12-15 files for completeness"""

    try:
        response_text = pipeline.router.generate(
            prompt,
            task_type="coding",
            temperature=0.3,
            max_tokens=4000,
        )

        # Parse JSON response
        import re
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        if not json_match:
            raise ValueError("No JSON found in response")

        project_data = json.loads(json_match.group())
        files = project_data.get("files", [])

        if not files:
            raise ValueError("No files generated")

        # Build ZIP in memory
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            project_folder = body.project_name.replace(" ", "_").lower()

            # Add each generated file
            for f in files:
                path    = f.get("path", "unnamed.txt")
                content = f.get("content", "")
                zf.writestr(f"{project_folder}/{path}", content)

            # Add setup instructions as a separate file
            instructions = project_data.get("setup_instructions", "")
            deps = project_data.get("dependencies", [])
            if instructions:
                zf.writestr(
                    f"{project_folder}/SETUP.md",
                    f"# Setup Instructions\n\n{instructions}\n\n"
                    f"## Dependencies\n\n" + "\n".join(f"- {d}" for d in deps)
                )

        zip_buffer.seek(0)

        filename = f"{body.project_name.replace(' ','_').lower()}.zip"
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Project-Files":     str(len(files)),
                "X-Project-Name":      body.project_name,
            }
        )

    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error: {e}\nResponse: {response_text[:500]}")
        return JSONResponse(
            status_code=500,
            content={"error": "Failed to parse project structure", "detail": str(e)}
        )
    except Exception as e:
        logger.error(f"Project generation error: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@router.post("/generate/file")
async def generate_file(body: FileRequest, request: Request):
    """Download a single generated file."""
    try:
        content_bytes = body.content.encode("utf-8")
        return StreamingResponse(
            io.BytesIO(content_bytes),
            media_type="text/plain",
            headers={
                "Content-Disposition": f'attachment; filename="{body.filename}"',
            }
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@router.post("/generate/code")
async def generate_code(request: Request):
    """
    Generate code for a specific task with explanation.
    """
    pipeline = get_pipeline(request)
    body = await request.json()

    task        = body.get("task", "")
    language    = body.get("language", "python")
    include_tests = body.get("include_tests", True)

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
        response = pipeline.router.generate(
            prompt,
            task_type="coding",
            temperature=0.2,
            max_tokens=3000,
        )
        return JSONResponse({"response": response, "language": language})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
