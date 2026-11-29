"""
backend/routers/generate.py
Add to backend/main.py:
    from backend.routers.generate import router as generate_router
    app.include_router(generate_router)
"""
import os, io, re, json, zipfile, time
from fastapi import APIRouter, Depends, Header, Request
from backend.routers.device_control import require_device_control
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import httpx
from monitoring.logger import get_logger

logger = get_logger("wisdom.router.generate")

async def _owner_gate(
    request: Request,
    x_device_control_secret: str = Header(default="", alias="X-Device-Control-Secret"),
) -> None:
    require_device_control(request, x_device_control_secret)


router = APIRouter(dependencies=[Depends(_owner_gate)])

class ProjectRequest(BaseModel):
    description: str
    project_name: str = "wisdom_project"
    language: str = "python"

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]", "_", text.lower().strip())[:30] or "project"

def _call_groq(prompt: str, max_tokens: int = 6000) -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        return ""
    try:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.15,
            },
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"# Error: {e}"

def _parse_files(raw: str, project_name: str) -> list[dict]:
    """Extract files from model output. Supports ## filename.ext + ``` blocks."""
    files = []
    # Pattern: ## filename then ```lang\ncode```
    pattern = re.compile(
        r"##\s*(?:📄\s*)?`?([^\n`]+\.[a-zA-Z0-9]+)`?\s*\n```[a-zA-Z0-9]*\n(.*?)```",
        re.DOTALL,
    )
    for name, content in pattern.findall(raw):
        name = name.strip()
        if "/" not in name:
            name = f"{project_name}/{name}"
        files.append({"path": name, "content": content.strip()})

    # Fallback: grab any ``` blocks if no structured files found
    if not files:
        blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", raw, re.DOTALL)
        for i, code in enumerate(blocks):
            if len(code.strip()) > 30:
                files.append({"path": f"{project_name}/main_{i}.py", "content": code.strip()})

    return files

@router.post("/generate/project")
async def generate_project(req: ProjectRequest):
    name = _slug(req.project_name or req.description[:30])

    prompt = f"""You are a senior {req.language} engineer. Build a complete, production-ready project.

PROJECT: {req.description}
PROJECT NAME: {name}
LANGUAGE: {req.language}

Output EVERY file using this EXACT format — no exceptions:

## filename.ext
```language
complete file content here
```

Rules:
- Minimum 8 files. Include: main file, config, utils, models/classes, tests, README.md, requirements.txt or package.json, .gitignore
- Every file must be COMPLETE — no placeholders, no "# TODO", no truncation
- All imports must be real and correct
- Include proper error handling
- README must have: description, installation steps, usage examples, project structure
- requirements.txt must list real package versions
- Tests must actually test the code

Start with the folder structure as a code block, then each file."""

    raw = _call_groq(prompt, max_tokens=6000)
    if not raw:
        return JSONResponse({"error": "Generation failed"}, status_code=500)

    files = _parse_files(raw, name)

    # ── Bug review + live scraper-selector verification ────────────────
    # This route used to go straight from one Groq call to a ZIP with no
    # review at all — that's how a project shipped with NEWS_SITE_URL =
    # "https://www.example.com/news" (a placeholder, not a real site) and
    # a bare `soup.find_all("h2")` selector with no class filter. Now
    # runs the same static bug review used elsewhere, plus a live check:
    # detection is done across ALL files combined (not just one file),
    # since generated projects commonly split the target URL into
    # config.py and the selector logic into a separate utils file.
    try:
        from backend.orchestrator import (
            _review_code_file_bugs, _detect_scrape_target,
            _verify_scraper_selectors, _fix_scraper_with_live_html,
        )
        groq_key = os.getenv("GROQ_API_KEY", "")
        review_langs = {"python", "javascript", "typescript"}

        def _lang_of(path: str) -> str:
            ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
            return {"py": "python", "js": "javascript", "ts": "typescript"}.get(ext, ext)

        for f in files:
            lang = _lang_of(f["path"])
            if lang in review_langs:
                fi = {"name": f["path"], "content": f["content"], "language": lang}
                review = _review_code_file_bugs(groq_key, fi)
                if review.get("has_bugs") and review.get("fixed_content"):
                    f["content"] = review["fixed_content"]

        # Cross-file scraper check: combine every file's content so a URL
        # defined in config.py and a selector used in scraper_utils.py
        # are both visible to the same detection pass.
        combined = "\n".join(f["content"] for f in files)
        target = _detect_scrape_target(combined)
        if target:
            combined_fi = {"name": "project", "content": combined, "language": "python"}
            verify = _verify_scraper_selectors(combined_fi)
            if verify.get("checked") and not verify.get("all_matched"):
                # Apply the fix to whichever real file actually contains
                # the broken selector text (the scraping-logic file),
                # not the synthetic combined blob.
                for f in files:
                    if any(sel.lstrip(".") in f["content"] for sel in verify["broken_selectors"]):
                        fi = {"name": f["path"], "content": f["content"], "language": _lang_of(f["path"]) or "python"}
                        fix = _fix_scraper_with_live_html(groq_key, fi, verify)
                        if fix.get("has_bugs") and fix.get("fixed_content"):
                            f["content"] = fix["fixed_content"]
                        break
    except Exception as e:
        logger.warning(f"generate/project review pass failed (non-fatal): {e}")

    # Always ensure README and .gitignore exist
    existing = {f["path"].split("/")[-1] for f in files}
    if "README.md" not in existing:
        files.append({"path": f"{name}/README.md", "content": f"# {name}\n\n{req.description}\n\n## Installation\n\n```bash\npip install -r requirements.txt\n```\n\n## Usage\n\n```bash\npython main.py\n```"})
    if ".gitignore" not in existing:
        files.append({"path": f"{name}/.gitignore", "content": "__pycache__/\n*.pyc\n*.egg-info/\ndist/\nbuild/\n.env\n*.log\n.DS_Store\nnode_modules/\n"})

    # Build ZIP in memory
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.writestr(f["path"], f["content"])
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{name}.zip"',
            "X-Project-Name": name,
            "X-Project-Files": str(len(files)),
            "Access-Control-Expose-Headers": "X-Project-Name, X-Project-Files",
        },
    )
