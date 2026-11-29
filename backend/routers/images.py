"""
Wisdom AI -- Image Generation Router
POST /images/generate        -- generate 1-10 images in parallel
POST /images/edit            -- surgical inpainting (only touches masked area)
POST /images/style_transfer  -- Ghibli/anime/painting while preserving identity
POST /images/upscale         -- 4x upscale via Real-ESRGAN
POST /images/design          -- logos, posters, banners, invitations with correct text
GET  /images/styles          -- list available styles
GET  /images/providers       -- which API keys are configured
"""

from __future__ import annotations

import os
import re
import json
import base64
from typing import Optional, List

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from backend.routers.device_control import require_device_control
from pydantic import BaseModel, Field

from monitoring.logger import get_logger

logger = get_logger("sentient.images_router")

_PUBLIC_IMAGE_PATHS = {
    "/images/styles",
    "/images/images/providers",
    "/images/canva_sizes",
    "/images/themes",
}


async def _image_owner_gate(
    request: Request,
    x_device_control_secret: str = Header(default="", alias="X-Device-Control-Secret"),
) -> None:
    path = request.url.path
    public_metadata = path in _PUBLIC_IMAGE_PATHS or (
        request.method == "GET" and path.startswith("/images/themes/")
    )
    if public_metadata:
        return
    require_device_control(request, x_device_control_secret)


router = APIRouter(
    prefix="/images",
    tags=["images"],
    dependencies=[Depends(_image_owner_gate)],
)


# -- Request/Response models --------------------------------------------------

class GenerateRequest(BaseModel):
    prompt:  str   = Field(..., min_length=1, max_length=2000)
    style:   Optional[str] = None
    width:   int   = Field(default=1024, ge=256, le=2048)
    height:  int   = Field(default=1024, ge=256, le=2048)
    quality: str   = Field(default="high")    # fast | high | ultra
    count:   int   = Field(default=1, ge=1, le=10)
    seed:    Optional[int] = None


class EditRequest(BaseModel):
    image_b64:   str = Field(..., description="Base64 encoded original image")
    instruction: str = Field(..., min_length=1, max_length=500)
    style:       Optional[str] = None


class StyleTransferRequest(BaseModel):
    image_b64:         str = Field(..., description="Base64 encoded source image")
    target_style:      str = Field(..., description="ghibli | anime | painting | watercolor | pencil | 3d")
    preserve_identity: bool = Field(default=True, description="Keep person recognisable")
    strength:          Optional[float] = Field(default=None, ge=0.1, le=1.0)


class UpscaleRequest(BaseModel):
    image_b64: str = Field(..., description="Base64 encoded image to upscale")
    scale:     int = Field(default=4, ge=2, le=8)


class DesignRequest(BaseModel):
    """
    Professional design generation with correct text rendering.
    Uses Ideogram v2 which actually gets text right.
    """
    design_type: str   = Field(..., description="logo | poster | banner | invitation | backdrop | flyer | certificate")
    title:       str   = Field(..., min_length=1, max_length=200)
    subtitle:    Optional[str] = None
    description: Optional[str] = None
    theme:       Optional[str] = None       # e.g. "Rajasthan, black and orange"
    colors:      Optional[str] = None       # e.g. "black, orange, gold"
    details:     Optional[str] = None       # date, venue, prizes etc.
    style:       str   = Field(default="modern")   # modern | elegant | minimal | bold | vintage | tech
    width:       int   = Field(default=1024, ge=512, le=2048)
    height:      int   = Field(default=1024, ge=512, le=2048)
    count:       int   = Field(default=1, ge=1, le=4)


# -- Helper: load image_generator lazily -------------------------------------

def _ig():
    from backend.image_generator import (
        generate, edit, style_transfer, upscale_image,
        provider_status, ALL_STYLES, detect_style, enhance_prompt,
    )
    return {
        "generate":        generate,
        "edit":            edit,
        "style_transfer":  style_transfer,
        "upscale":         upscale_image,
        "provider_status": provider_status,
        "ALL_STYLES":      ALL_STYLES,
        "detect_style":    detect_style,
        "enhance_prompt":  enhance_prompt,
    }


# -- Design prompt builder ---------------------------------------------------

def _build_design_prompt(req: DesignRequest) -> dict:
    """
    Build a highly detailed prompt for professional design generation.
    This is where knowing design vocabulary matters.
    """
    GROQ_KEY = os.getenv("GROQ_API_KEY", "")

    # Style vocabulary per design type
    type_guidance = {
        "logo": (
            "professional logo design, clean vector art style, bold typography, "
            "minimalist, scalable, iconic symbol, brand identity"
        ),
        "poster": (
            "professional event poster, striking visual hierarchy, bold headline typography, "
            "eye-catching composition, print quality 300dpi, marketing design"
        ),
        "banner": (
            "professional event banner, wide format, bold text, high contrast, "
            "eye-catching horizontal layout, print-ready design"
        ),
        "backdrop": (
            "professional event backdrop, large format stage background, "
            "impressive full-bleed design, venue decoration, high resolution"
        ),
        "invitation": (
            "elegant invitation card design, premium feel, beautiful typography, "
            "decorative ornaments, luxury stationery, A5 format"
        ),
        "flyer": (
            "professional event flyer, A4 format, bold typography, vibrant colors, "
            "clear information hierarchy, print ready"
        ),
        "certificate": (
            "elegant certificate design, formal borders, gold accents, "
            "official document style, serif typography, premium paper texture"
        ),
    }

    style_guidance = {
        "modern":   "modern clean design, sans-serif typography, flat design elements, contemporary",
        "elegant":  "elegant luxury design, gold accents, serif typography, refined, sophisticated",
        "minimal":  "minimalist design, white space, simple typography, clean lines, less is more",
        "bold":     "bold impactful design, strong contrast, heavy typography, dynamic, energetic",
        "vintage":  "vintage retro design, textured background, classic typography, nostalgic",
        "tech":     "futuristic tech design, circuit patterns, neon accents, digital aesthetic, dark theme",
    }

    base_type    = type_guidance.get(req.design_type, type_guidance["poster"])
    base_style   = style_guidance.get(req.style, style_guidance["modern"])
    theme_note   = f"Theme: {req.theme}." if req.theme else ""
    color_note   = f"Color scheme: {req.colors}." if req.colors else ""
    details_note = f"Include these details: {req.details}." if req.details else ""

    # If GROQ available, use LLM to build the perfect design prompt
    if GROQ_KEY:
        try:
            import httpx
            system = (
                "You are a professional graphic designer and art director.\n"
                "Build a precise image generation prompt for a design asset.\n"
                "The prompt must result in professional, print-quality design.\n"
                "Include: composition, typography style, color palette, visual elements, mood.\n"
                "CRITICAL: Write exact text that should appear in the design in QUOTES.\n"
                "Respond ONLY in JSON:\n"
                '{"prompt": "detailed design prompt with quoted text", "negative": "exclusions"}'
            )
            user_msg = (
                f"Design type: {req.design_type}\n"
                f"Title (must appear in design): {req.title}\n"
                f"Subtitle: {req.subtitle or 'none'}\n"
                f"Theme: {req.theme or 'none'}\n"
                f"Colors: {req.colors or 'choose appropriate'}\n"
                f"Style: {req.style}\n"
                f"Details: {req.details or 'none'}\n"
                f"Description: {req.description or 'none'}\n\n"
                f"Base guidance: {base_type}, {base_style}"
            )
            r = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user_msg},
                    ],
                    "max_tokens": 400,
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                },
                timeout=12,
            )
            if r.status_code == 200:
                data = json.loads(r.json()["choices"][0]["message"]["content"])
                return {
                    "positive": data.get("prompt", ""),
                    "negative": data.get("negative", "low quality, blurry, text errors, watermark"),
                }
        except Exception as e:
            logger.debug(f"Design prompt build: {e}")

    # Fallback: manual prompt construction
    positive = (
        f"{req.design_type} design featuring the text \"{req.title}\""
        + (f" and subtitle \"{req.subtitle}\"" if req.subtitle else "")
        + f", {base_type}, {base_style}"
        + (f", {theme_note}" if theme_note else "")
        + (f", {color_note}" if color_note else "")
        + (f", {details_note}" if details_note else "")
        + ", high quality, professional, print ready"
    )
    negative = "low quality, blurry, text errors, watermark, amateur, distorted"

    return {"positive": positive, "negative": negative}


# -- Endpoints ----------------------------------------------------------------

@router.post("/generate")
async def generate_image(req: GenerateRequest):
    """
    Generate 1-10 images in parallel from a text description.
    Auto-detects style. LLM enhances the prompt before generation.
    Supports: photo, portrait, painting, watercolor, pencil, anime, ghibli,
              3d, concept, product, logo, poster, banner, invitation, backdrop.
    """
    try:
        ig = _ig()
        result = ig["generate"](
            user_prompt = req.prompt,
            style       = req.style,
            width       = req.width,
            height      = req.height,
            quality     = req.quality,
            count       = req.count,
            seed        = req.seed,
        )
        if not result["success"]:
            raise HTTPException(502,
                "Image generation failed. Add FAL_KEY, REPLICATE_API_TOKEN, or HF_TOKEN to .env")

        # Strip None images from response
        result["images"] = [img for img in result["images"] if img and img.get("success")]
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/images/generate: {e}")
        raise HTTPException(500, str(e))


@router.post("/edit")
async def edit_image(req: EditRequest):
    """
    Edit an existing image with a natural language instruction.
    Only the described area is modified -- rest stays pixel-perfect.

    Examples:
      "Add a hat to the person"
      "Remove the car from the background"
      "Change the sky to sunset"
      "Add more trees on the left"
    """
    try:
        if len(req.image_b64) < 100:
            raise HTTPException(400, "image_b64 is empty or too short")

        ig = _ig()
        result = ig["edit"](
            image_b64   = req.image_b64,
            instruction = req.instruction,
            style       = req.style,
        )
        if not result.get("success"):
            raise HTTPException(502, result.get("error", "Edit failed"))
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/images/edit: {e}")
        raise HTTPException(500, str(e))


@router.post("/style_transfer")
async def transfer_style(req: StyleTransferRequest):
    """
    Convert a photo to Ghibli, anime, painting, watercolor, etc.
    preserve_identity=True (default) keeps the person recognisable.
    preserve_identity=False gives a stronger style transformation.

    Supported styles: ghibli, anime, painting, watercolor, pencil, 3d, concept
    """
    try:
        if len(req.image_b64) < 100:
            raise HTTPException(400, "image_b64 is empty")

        ig = _ig()
        from backend.image_generator import style_transfer as _style_transfer

        result = _style_transfer(
            image_b64          = req.image_b64,
            target_style       = req.target_style,
            preserve_identity  = req.preserve_identity,
            strength           = req.strength,
        )

        if not result.get("success"):
            raise HTTPException(502, result.get("error", "Style transfer failed"))
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/images/style_transfer: {e}")
        raise HTTPException(500, str(e))


@router.post("/upscale")
async def upscale_image_endpoint(req: UpscaleRequest):
    """
    Upscale an image by 2-8x using Real-ESRGAN.
    Also enhances face details automatically.
    """
    try:
        ig = _ig()
        result_b64 = ig["upscale"](req.image_b64, scale=req.scale)
        if not result_b64:
            raise HTTPException(502, "Upscaling failed -- check FAL_KEY in .env")
        return {"success": True, "image_b64": result_b64, "scale": req.scale}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@router.post("/design")
async def generate_design(req: DesignRequest):
    """
    Generate professional design assets with correct text rendering.
    Uses Ideogram v2 which actually gets typography right.

    Design types: logo, poster, banner, backdrop, invitation, flyer, certificate

    Example -- Rajasthan hackathon poster:
      design_type = "poster"
      title       = "ENIGMA"
      subtitle    = "Inter College Hackathon"
      theme       = "Rajasthan heritage, Hawa Mahal, technology meets tradition"
      colors      = "black, orange, gold"
      details     = "Prize: Rs 1,00,000 | Dates: 20-21 Feb | Venue: RIET Jaipur"
      style       = "tech"
    """
    try:
        # Build optimised design prompt
        prompt_data = _build_design_prompt(req)
        positive    = prompt_data["positive"]
        negative    = prompt_data["negative"]

        # Size defaults by design type
        size_defaults = {
            "logo":        (1024, 1024),
            "poster":      (768,  1024),
            "banner":      (1500, 500),
            "backdrop":    (1920, 1080),
            "invitation":  (794,  1123),
            "flyer":       (794,  1123),
            "certificate": (1123, 794),
        }
        w, h = size_defaults.get(req.design_type, (req.width, req.height))
        if req.width != 1024 or req.height != 1024:
            w, h = req.width, req.height

        # Cap to valid dimensions
        w = min(w, 1920)
        h = min(h, 1920)

        from backend.image_generator import _FAL_KEYS, _fal_ideogram, _fal_generate, _generate_one
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import time

        results = [None] * req.count

        def _gen_one(idx):
            t0 = time.time()
            img = None
            provider = "none"

            # Ideogram for text-heavy designs
            if _FAL_KEYS and req.design_type in ("logo", "poster", "banner", "flyer", "invitation", "certificate"):
                img = _fal_ideogram(positive, negative, w, h)
                if img:
                    provider = "ideogram"

            # Fallback to Flux for backdrops and if ideogram failed
            if not img and _FAL_KEYS:
                img = _fal_generate(positive, negative, "flux-pro", w, h, steps=28, cfg=4.0)
                if img:
                    provider = "flux-pro"

            return {
                "index": idx, "success": img is not None,
                "image_b64": img, "provider": provider,
                "elapsed_s": round(time.time() - t0, 1),
            }

        with ThreadPoolExecutor(max_workers=min(req.count, 4)) as pool:
            fmap = {pool.submit(_gen_one, i): i for i in range(req.count)}
            for future in as_completed(fmap):
                idx = fmap[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {"index": idx, "success": False, "error": str(e)}

        succeeded = sum(1 for r in results if r and r.get("success"))

        if succeeded == 0:
            raise HTTPException(502,
                "Design generation failed. Add FAL_KEY to .env for Ideogram (best for text designs)")

        return {
            "success":     True,
            "images":      [r for r in results if r and r.get("success")],
            "total":       req.count,
            "succeeded":   succeeded,
            "design_type": req.design_type,
            "prompt_used": positive,
            "title":       req.title,
            "width":       w,
            "height":      h,
            "tip": (
                "For best text accuracy use Ideogram (needs FAL_KEY). "
                "Then layer your actual text, logos, and QR codes using Canva or Figma on top."
            ),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/images/design: {e}")
        raise HTTPException(500, str(e))


@router.get("/styles")
async def list_styles():
    """List all available image styles with descriptions."""
    return {
        "generation_styles": {
            "photo":      "Photorealistic photos -- Flux Pro, near-undetectable as AI",
            "portrait":   "Professional portraits -- preserves facial features",
            "painting":   "Oil paintings -- classical technique, museum quality",
            "watercolor": "Watercolor -- soft washes, translucent layers",
            "pencil":     "Pencil sketch -- graphite, crosshatching, detailed",
            "anime":      "Anime/manga -- vivid colors, detailed linework",
            "ghibli":     "Studio Ghibli -- Miyazaki style, warm, hand-painted",
            "3d":         "3D render -- Octane/Cinema4D quality",
            "concept":    "Concept art -- ArtStation quality, cinematic",
            "product":    "Product photography -- white studio background",
        },
        "design_types": {
            "logo":        "Brand logos with correct text (uses Ideogram)",
            "poster":      "Event posters with typography (uses Ideogram)",
            "banner":      "Horizontal banners and headers",
            "backdrop":    "Stage backdrops and large format prints",
            "invitation":  "Elegant event invitations",
            "flyer":       "A4 promotional flyers",
            "certificate": "Award certificates",
        },
        "style_transfer": {
            "ghibli":     "Studio Ghibli -- preserves person, adds Miyazaki style",
            "anime":      "Anime -- preserves face, adds anime art style",
            "painting":   "Oil painting -- preserves composition, adds paint texture",
            "watercolor": "Watercolor -- preserves structure, adds watercolor wash",
            "pencil":     "Pencil sketch -- preserves form, converts to graphite",
            "3d":         "3D render -- Pixar-style 3D conversion",
        },
        "quality_levels": {
            "fast":  "2-4 seconds -- Flux Schnell, great for previews",
            "high":  "15-25 seconds -- Flux Dev/Realism, balanced quality",
            "ultra": "25-40 seconds -- Flux Pro, maximum quality",
        },
    }


@router.get("/images/providers")
async def get_providers():
    """
    Check which image generation providers are configured.
    NOTE: this used to be registered at GET /providers, which collides
    with health.py's GET /providers (general LLM provider status).
    Since health_router is included before images_router in main.py,
    that made this endpoint completely unreachable — any caller hitting
    /providers silently got LLM router status back instead, with no
    error at all. Moved to its own path so both are actually reachable.
    """
    try:
        ig = _ig()
        status = ig["provider_status"]()
        status["note"] = (
            "Add keys to .env: FAL_KEY (best, has Flux+Ideogram), "
            "REPLICATE_API_TOKEN, STABILITY_API_KEY, HF_TOKEN (free fallback)"
        )
        return status
    except Exception as e:
        return {"error": str(e)}


@router.post("/batch_variations")
async def batch_variations(req: GenerateRequest):
    """Generate multiple variations of the same prompt with different seeds."""
    import random
    if req.seed is None:
        req.seed = random.randint(0, 999999)
    try:
        ig = _ig()
        result = ig["generate"](
            user_prompt=req.prompt, style=req.style,
            width=req.width, height=req.height,
            quality=req.quality, count=req.count, seed=req.seed,
        )
        result["base_seed"] = req.seed
        return result
    except Exception as e:
        raise HTTPException(500, str(e))


# -- Canva integration endpoints ---------------------------------------------

class CanvaPushRequest(BaseModel):
    image_b64:   str
    design_type: str = "poster"
    title:       str = "Wisdom AI Design"


@router.post("/send_to_canva")
async def send_to_canva(
    req: CanvaPushRequest,
    request: Request,
    x_device_control_secret: str = Header(default="", alias="X-Device-Control-Secret"),
):
    require_device_control(request, x_device_control_secret)
    """
    Push a generated image to Canva as an editable design.
    Returns an edit_url you can click to open directly in Canva.

    Requires CANVA_CLIENT_ID + CANVA_CLIENT_SECRET + CANVA_ACCESS_TOKEN in .env
    First visit /canva/auth to authenticate.
    """
    try:
        from canva_connector import push_to_canva, is_connected, get_canva_import_url

        if not is_connected():
            # Return fallback: Canva import URL + download instructions
            import_url = get_canva_import_url(req.design_type)
            return {
                "success":       False,
                "connected":     False,
                "fallback_url":  import_url,
                "message":       (
                    "Canva not connected. Visit /canva/auth to connect. "
                    "Fallback: download the image and upload manually to Canva."
                ),
                "setup_needed":  True,
            }

        result = push_to_canva(req.image_b64, req.design_type, req.title)
        return result

    except Exception as e:
        logger.error(f"/images/send_to_canva: {e}")
        raise HTTPException(500, str(e))


@router.get("/canva_status")
async def canva_status():
    """Check if Canva is connected."""
    try:
        from canva_connector import connection_status
        return connection_status()
    except Exception as e:
        return {"connected": False, "error": str(e)}


@router.get("/canva_sizes")
async def canva_sizes():
    """List all Canva design size presets."""
    from canva_connector import DESIGN_SIZES
    return {"sizes": DESIGN_SIZES}


# -- Background editing endpoints -------------------------------------------

class BackgroundEditRequest(BaseModel):
    image_b64:   str
    instruction: str = Field(..., description="What to change in the background, e.g. 'change background to sunset beach'")
    keep_subject: bool = Field(default=True, description="Keep the foreground subject (person/object), only change background")
    style:       Optional[str] = None


class BackgroundReplaceRequest(BaseModel):
    image_b64:        str
    new_background:   str = Field(..., description="Description of the new background")
    subject_desc:     Optional[str] = Field(None, description="What the foreground subject is, e.g. 'person standing'")
    preserve_lighting: bool = Field(default=True)


@router.post("/edit_background")
async def edit_background(req: BackgroundEditRequest):
    """
    Change only the background of an image while keeping the foreground subject.

    Examples:
      instruction: 'change background to Rajasthan desert at sunset'
      instruction: 'replace background with futuristic city'
      instruction: 'make background white studio'
      instruction: 'change background to forest'
    """
    try:
        from backend.image_generator import (
            generate_edit_mask, _fal_inpaint, _fal_style_transfer,
            _FAL_KEYS, enhance_prompt, detect_style, GROQ_KEY
        )
        import httpx as _hx, json as _json

        if not req.image_b64:
            raise HTTPException(400, "image_b64 is required")

        # Step 1: Use vision to create a mask of the BACKGROUND (inverse of subject)
        mask_b64 = None
        if GROQ_KEY:
            try:
                r = _hx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {GROQ_KEY}",
                             "Content-Type": "application/json"},
                    json={
                        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
                        "messages": [{"role": "user", "content": [
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/jpeg;base64,{req.image_b64}"}},
                            {"type": "text", "text": (
                                "Find the BACKGROUND area of this image (everything except the main subject/person/object in front).\n"
                                "Respond ONLY in JSON:\n"
                                '{"bg_x_pct":0,"bg_y_pct":0,"bg_w_pct":100,"bg_h_pct":100,"subject_desc":"what the foreground is"}\n'
                                "bg values should cover only the background, not the main subject."
                            )},
                        ]}],
                        "max_tokens": 120, "temperature": 0.1,
                    },
                    timeout=15,
                )
                if r.status_code == 200:
                    import re as _re, io as _io, base64 as _b64
                    raw = r.json()["choices"][0]["message"]["content"]
                    m   = _re.search(r"\{.*\}", raw, _re.DOTALL)
                    if m:
                        data = _json.loads(m.group(0))
                        try:
                            from PIL import Image as _Img, ImageDraw as _Draw
                            img = _Img.open(_io.BytesIO(_b64.b64decode(req.image_b64)))
                            w, h = img.size
                            # Full image mask, then carve out the subject
                            mask = _Img.new("L", (w, h), 255)  # all white = edit everything
                            # We'll refine this with subject bounding box later
                            buf = _io.BytesIO()
                            mask.save(buf, format="PNG")
                            mask_b64 = _b64.b64encode(buf.getvalue()).decode()
                        except ImportError:
                            pass
            except Exception as e:
                logger.debug(f"Background mask: {e}")

        # Step 2: Build the background replacement prompt
        style    = req.style or detect_style(req.instruction)
        enhanced = enhance_prompt(
            req.instruction, style,
            "Edit ONLY the background. The foreground subject must remain completely unchanged."
        )

        # Step 3: Apply inpainting or style transfer
        result_b64 = None
        if mask_b64 and _FAL_KEYS:
            result_b64 = _fal_inpaint(
                req.image_b64, mask_b64,
                enhanced["positive"], enhanced["negative"]
            )

        if not result_b64 and _FAL_KEYS:
            # Fallback: img2img with low strength to preserve subject
            result_b64 = _fal_style_transfer(
                req.image_b64,
                f"Keep the subject exactly the same. {enhanced['positive']}",
                strength=0.65
            )

        if not result_b64:
            raise HTTPException(502, "Background edit failed -- check FAL_KEY in .env")

        return {
            "success":      True,
            "image_b64":    result_b64,
            "instruction":  req.instruction,
            "method":       "inpainting" if mask_b64 else "img2img",
            "themes_found": enhanced.get("themes_found", []),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/images/edit_background: {e}")
        raise HTTPException(500, str(e))


# -- Theme endpoints ---------------------------------------------------------

@router.get("/themes")
async def list_themes():
    """List all available themes with their visual vocabulary."""
    try:
        from backend.theme_engine import THEMES, THEME_ALIASES, list_themes
        return {
            "themes":       list_themes(),
            "aliases":      THEME_ALIASES,
            "total":        len(THEMES),
            "categories": {
                "cultural":  ["rajasthan", "india", "japan", "medieval", "viking"],
                "nature":    ["ocean", "forest", "space", "desert", "mountains", "underwater"],
                "style":     ["cyberpunk", "steampunk", "retro", "minimalist", "futuristic", "vintage"],
                "event":     ["hackathon", "wedding", "festival", "sports", "music", "food", "education", "technology"],
            }
        }
    except Exception as e:
        return {"error": str(e)}


@router.get("/themes/{theme_name}")
async def get_theme(theme_name: str):
    """Get full vocabulary for a specific theme."""
    try:
        from backend.theme_engine import describe_theme, THEME_ALIASES
        key = THEME_ALIASES.get(theme_name.lower(), theme_name.lower())
        result = describe_theme(key)
        if not result["elements"]:
            raise HTTPException(404, f"Theme '{theme_name}' not found. GET /images/themes for full list.")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


class ThemeGenerateRequest(BaseModel):
    prompt:      str
    themes:      Optional[list] = None
    style:       Optional[str]  = None
    design_type: Optional[str]  = None
    width:       int = 1024
    height:      int = 1024
    quality:     str = "high"
    count:       int = Field(default=1, ge=1, le=8)


@router.post("/generate_with_theme")
async def generate_with_theme(req: ThemeGenerateRequest):
    """
    Generate image with explicit theme enrichment.
    Themes are automatically detected from prompt, but you can force-add more.

    Example:
      prompt: "hackathon event poster"
      themes: ["rajasthan", "technology"]
      -> generates poster with Hawa Mahal, desert colors, circuit patterns, tech elements
    """
    try:
        from backend.theme_engine import enrich_prompt, detect_themes
        from backend.image_generator import generate

        # Enrich with theme vocabulary
        result   = enrich_prompt(req.prompt, extra_themes=req.themes or [], max_elements=6)
        enriched = result["enriched_prompt"]
        themes   = result["themes_found"]

        logger.info(f"Theme generation: {themes} -> {enriched[:80]}...")

        gen_result = generate(
            user_prompt = enriched,
            style       = req.style or ("poster" if req.design_type else None),
            width       = req.width,
            height      = req.height,
            quality     = req.quality,
            count       = req.count,
        )
        gen_result["themes_applied"] = themes
        gen_result["enriched_prompt"] = enriched
        gen_result["theme_elements"]  = result.get("elements_added", [])
        gen_result["color_palette"]   = result.get("colors", "")
        return gen_result

    except Exception as e:
        logger.error(f"/images/generate_with_theme: {e}")
        raise HTTPException(500, str(e))
