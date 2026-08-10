"""
Wisdom AI - Professional Image Generation and Editing
Multi-provider system: fal.ai -> Replicate -> HuggingFace -> Stability AI
Supports batch generation, style transfer, inpainting, and design assets.
"""

from __future__ import annotations

import os
import io
import re
import json
import time
import base64
import httpx
import threading
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from monitoring.logger import get_logger

logger = get_logger("sentient.image_gen")

# -- API key rotation (supports FAL_KEY, FAL_KEY_1, FAL_KEY_2, ...) ----------
def _collect_keys(prefix: str) -> list:
    keys = []
    base = os.getenv(prefix, "")
    if base:
        keys.append(base)
    for i in range(1, 11):
        k = os.getenv(f"{prefix}_{i}", "")
        if k:
            keys.append(k)
    return keys

_FAL_KEYS         = _collect_keys("FAL_KEY")
_REPLICATE_TOKENS = _collect_keys("REPLICATE_API_TOKEN")
_HF_TOKENS        = _collect_keys("HF_TOKEN")
_STABILITY_KEYS   = _collect_keys("STABILITY_API_KEY")
GROQ_KEY          = os.getenv("GROQ_API_KEY", "")

_fal_cycle       = itertools.cycle(_FAL_KEYS)         if _FAL_KEYS         else None
_replicate_cycle = itertools.cycle(_REPLICATE_TOKENS) if _REPLICATE_TOKENS else None
_hf_cycle        = itertools.cycle(_HF_TOKENS)        if _HF_TOKENS        else None
_stability_cycle = itertools.cycle(_STABILITY_KEYS)   if _STABILITY_KEYS   else None
_key_lock        = threading.Lock()

def _next_fal()        -> str: return next(_fal_cycle)       if _fal_cycle       else ""
def _next_replicate()  -> str: return next(_replicate_cycle) if _replicate_cycle else ""
def _next_hf()         -> str: return next(_hf_cycle)        if _hf_cycle        else ""
def _next_stability()  -> str: return next(_stability_cycle) if _stability_cycle else ""

# -- Model IDs ----------------------------------------------------------------
FAL_MODELS = {
    "flux-pro":     "fal-ai/flux-pro",
    "flux-schnell": "fal-ai/flux/schnell",
    "flux-dev":     "fal-ai/flux/dev",
    "flux-fill":    "fal-ai/flux/dev/image-to-image",
    "flux-realism": "fal-ai/flux-realism",
    "upscale":      "fal-ai/real-esrgan",
    "sdxl":         "fal-ai/fast-sdxl",
    "ideogram":     "fal-ai/ideogram/v2",
}

REPLICATE_MODELS = {
    "flux-schnell": "black-forest-labs/flux-schnell",
    "flux-dev":     "black-forest-labs/flux-dev",
    "sdxl":         "stability-ai/sdxl:39ed52f2319f9c42ca1a01a0aaa1b83b",
    "upscale":      "nightmareai/real-esrgan:42fed1c4974146d4d2414e2be2c5277c",
}

HF_MODELS = {
    "flux-schnell": "black-forest-labs/FLUX.1-schnell",
    "sdxl":         "stabilityai/stable-diffusion-xl-base-1.0",
    "realistic":    "SG161222/Realistic_Vision_V6.0_B1_noVAE",
    "anime":        "cagliostrolab/animagine-xl-3.1",
}

ALL_STYLES = [
    "photo", "portrait", "painting", "watercolor", "pencil",
    "anime", "ghibli", "3d", "concept", "product",
    "logo", "poster", "banner", "invitation", "backdrop",
]

# -- Style profiles -----------------------------------------------------------
STYLE_PROFILES = {
    "photo": {
        "suffix":  "RAW photo, 8K UHD, DSLR, natural lighting, film grain, sharp focus, photorealistic",
        "neg":     "cartoon, illustration, painting, low quality, blurry, watermark, CGI",
        "model":   "flux-pro", "cfg": 3.5, "steps": 28,
    },
    "portrait": {
        "suffix":  "professional portrait, 85mm lens, f/1.8, studio lighting, catchlight in eyes, 8K, photorealistic, detailed skin",
        "neg":     "blurry, distorted face, extra fingers, cartoon, overexposed, plastic skin",
        "model":   "flux-realism", "cfg": 3.5, "steps": 28,
    },
    "painting": {
        "suffix":  "oil painting, masterpiece, rich color palette, visible brushstrokes, museum quality, classical technique, textured canvas",
        "neg":     "photo, low quality, blurry, watermark, digital art",
        "model":   "flux-dev", "cfg": 7.0, "steps": 25,
    },
    "watercolor": {
        "suffix":  "watercolor painting, soft washes, translucent layers, wet-on-wet technique, delicate details, white paper showing, artistic",
        "neg":     "oil paint, photo, low quality, dark, muddy colors",
        "model":   "flux-dev", "cfg": 6.5, "steps": 25,
    },
    "pencil": {
        "suffix":  "detailed pencil sketch, graphite drawing, crosshatching, precise lines, subtle shading, professional illustration, textured paper",
        "neg":     "color, photo, painting, low quality, digital art",
        "model":   "sdxl", "cfg": 7.5, "steps": 30,
    },
    "anime": {
        "suffix":  "high quality anime, masterpiece, vivid colors, detailed linework, professional illustration, Studio quality, clean art style",
        "neg":     "low quality, blurry, ugly, distorted, realistic photo, bad anatomy, watermark",
        "model":   "flux-dev", "cfg": 7.0, "steps": 25,
    },
    "ghibli": {
        "suffix":  "Studio Ghibli style, Hayao Miyazaki, soft watercolor, warm lighting, hand-drawn animation style, lush backgrounds, gentle atmosphere",
        "neg":     "photo, dark, violent, low quality, 3D render, sharp edges",
        "model":   "flux-dev", "cfg": 7.0, "steps": 28,
    },
    "3d": {
        "suffix":  "3D render, octane render, cinema 4D, physically based rendering, 8K, hyper realistic, professional 3D art",
        "neg":     "flat, 2D, low quality, cartoon, sketch",
        "model":   "flux-pro", "cfg": 4.0, "steps": 28,
    },
    "concept": {
        "suffix":  "concept art, digital painting, professional concept artist, cinematic lighting, ArtStation quality, highly detailed",
        "neg":     "low quality, blurry, watermark, amateur",
        "model":   "flux-dev", "cfg": 6.5, "steps": 25,
    },
    "product": {
        "suffix":  "professional product photography, white studio background, soft box lighting, commercial photography, sharp details, 8K",
        "neg":     "dark background, shadows, cluttered, blurry, amateur",
        "model":   "flux-pro", "cfg": 3.5, "steps": 28,
    },
    "logo": {
        "suffix":  "professional logo design, clean vector style, minimalist, bold typography, scalable, transparent background, graphic design",
        "neg":     "photo, complex, busy, low quality, watermark, text errors",
        "model":   "ideogram", "cfg": 7.0, "steps": 30,
    },
    "poster": {
        "suffix":  "professional event poster design, bold typography, striking visuals, high contrast, print quality, graphic design, marketing",
        "neg":     "blurry, low quality, amateur, cluttered, text errors",
        "model":   "ideogram", "cfg": 7.0, "steps": 30,
    },
    "banner": {
        "suffix":  "professional banner design, wide format, bold text, eye-catching, high resolution, print ready",
        "neg":     "low quality, blurry, cluttered, text errors",
        "model":   "ideogram", "cfg": 7.0, "steps": 30,
    },
    "invitation": {
        "suffix":  "elegant invitation design, premium feel, beautiful typography, decorative elements, luxury, print quality",
        "neg":     "cheap, low quality, cluttered, text errors, blurry",
        "model":   "ideogram", "cfg": 7.0, "steps": 30,
    },
    "backdrop": {
        "suffix":  "professional event backdrop, stage background, large format print, impressive visual, high resolution, venue decoration",
        "neg":     "low quality, blurry, text errors",
        "model":   "flux-pro", "cfg": 4.0, "steps": 28,
    },
    "general": {
        "suffix":  "masterpiece, best quality, highly detailed, 8K, professional, sharp",
        "neg":     "low quality, blurry, distorted, ugly, watermark, extra limbs",
        "model":   "flux-schnell", "cfg": 3.5, "steps": 4,
    },
}


# -- Style detection ----------------------------------------------------------

def detect_style(prompt: str) -> str:
    p = prompt.lower()
    if any(w in p for w in ["logo", "brand mark", "icon design"]):
        return "logo"
    if any(w in p for w in ["poster", "flyer", "event poster"]):
        return "poster"
    if any(w in p for w in ["banner", "backdrop", "stage background"]):
        return "banner"
    if any(w in p for w in ["invitation", "invite", "wedding card"]):
        return "invitation"
    if any(w in p for w in ["backdrop", "event backdrop"]):
        return "backdrop"
    if any(w in p for w in ["ghibli", "miyazaki"]):
        return "ghibli"
    if any(w in p for w in ["anime", "manga", "cartoon"]):
        return "anime"
    if any(w in p for w in ["painting", "oil paint", "acrylic", "impressionist"]):
        return "painting"
    if any(w in p for w in ["watercolor", "watercolour"]):
        return "watercolor"
    if any(w in p for w in ["pencil", "sketch", "graphite", "charcoal"]):
        return "pencil"
    if any(w in p for w in ["3d render", "cgi", "blender", "octane"]):
        return "3d"
    if any(w in p for w in ["concept art", "artstation"]):
        return "concept"
    if any(w in p for w in ["product shot", "product photo"]):
        return "product"
    if any(w in p for w in ["portrait", "headshot", "face"]):
        return "portrait"
    if any(w in p for w in ["photo", "photograph", "realistic", "real", "dslr"]):
        return "photo"
    return "photo"


# -- Prompt enhancement -------------------------------------------------------

def enhance_prompt(user_prompt: str, style: str, extra_ctx: str = "") -> dict:
    profile = STYLE_PROFILES.get(style, STYLE_PROFILES["general"])

    # Apply theme enrichment first (adds cultural/style/nature vocabulary)
    try:
        from backend.theme_engine import enrich_prompt, detect_themes
        theme_result = enrich_prompt(user_prompt, max_elements=5)
        base_prompt  = theme_result["enriched_prompt"]
        themes_found = theme_result["themes_found"]
        color_hint   = theme_result["colors"]
    except Exception:
        base_prompt  = user_prompt
        themes_found = []
        color_hint   = ""

    if not GROQ_KEY:
        return {
            "positive":     f"{base_prompt}, {profile['suffix']}",
            "negative":     profile["neg"],
            "title":        user_prompt[:60],
            "themes_found": themes_found,
        }

    system = (
        "You are an expert AI image prompt engineer.\n"
        f"Style: {style}\n"
        + (f"Detected themes: {', '.join(themes_found)}\n" if themes_found else "")
        + (f"Suggested color palette: {color_hint}\n" if color_hint else "")
        + "\nRules:\n"
        "- Preserve the core subject exactly\n"
        "- Integrate the theme elements naturally -- do not list them mechanically\n"
        "- Add lighting, composition, texture, atmosphere specific to this style and theme\n"
        "- Do NOT add subjects the user did not request\n"
        "- Keep under 130 words\n\n"
        "Respond ONLY in JSON:\n"
        '{"positive": "enhanced prompt", "negative": "exclusions", "title": "short title"}'
    )

    try:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": f"User request: {base_prompt}\n{extra_ctx}"},
                ],
                "max_tokens": 350,
                "temperature": 0.4,
                "response_format": {"type": "json_object"},
            },
            timeout=12,
        )
        if r.status_code == 200:
            data = json.loads(r.json()["choices"][0]["message"]["content"])
            data["positive"]     = data.get("positive", base_prompt) + ", " + profile["suffix"]
            data["negative"]     = data.get("negative", "") + ", " + profile["neg"]
            data["themes_found"] = themes_found
            return data
    except Exception as e:
        logger.debug(f"Prompt enhancement: {e}")

    return {
        "positive":     f"{base_prompt}, {profile['suffix']}",
        "negative":     profile["neg"],
        "title":        user_prompt[:60],
        "themes_found": themes_found,
    }



# -- Providers ----------------------------------------------------------------

def _fal_generate(prompt, negative, model="flux-schnell",
                  width=1024, height=1024, steps=4, cfg=3.5, seed=None):
    with _key_lock:
        key = _next_fal()
    if not key:
        return None
    model_id = FAL_MODELS.get(model, FAL_MODELS["flux-schnell"])
    payload = {
        "prompt": prompt, "negative_prompt": negative,
        "image_size": {"width": width, "height": height},
        "num_inference_steps": steps, "guidance_scale": cfg,
        "num_images": 1, "enable_safety_checker": False, "output_format": "jpeg",
    }
    if seed is not None:
        payload["seed"] = seed
    try:
        r = httpx.post(f"https://fal.run/{model_id}",
                       headers={"Authorization": f"Key {key}", "Content-Type": "application/json"},
                       json=payload, timeout=90)
        if r.status_code == 200:
            images = r.json().get("images", [])
            if images:
                img_r = httpx.get(images[0].get("url", ""), timeout=30)
                if img_r.status_code == 200:
                    return base64.b64encode(img_r.content).decode()
        elif r.status_code == 429:
            logger.warning("fal.ai rate limit -- rotating key")
    except Exception as e:
        logger.warning(f"fal.ai: {e}")
    return None


def _fal_ideogram(prompt, negative, width=1024, height=1024):
    """Ideogram v2 via fal.ai -- best for text-in-images (logos, posters, banners)."""
    with _key_lock:
        key = _next_fal()
    if not key:
        return None
    try:
        r = httpx.post("https://fal.run/fal-ai/ideogram/v2",
                       headers={"Authorization": f"Key {key}", "Content-Type": "application/json"},
                       json={
                           "prompt": prompt,
                           "negative_prompt": negative,
                           "aspect_ratio": "1:1",
                           "style": "DESIGN",
                           "magic_prompt_option": "AUTO",
                       }, timeout=60)
        if r.status_code == 200:
            images = r.json().get("images", [])
            if images:
                img_r = httpx.get(images[0].get("url", ""), timeout=30)
                if img_r.status_code == 200:
                    return base64.b64encode(img_r.content).decode()
    except Exception as e:
        logger.warning(f"Ideogram: {e}")
    return None


def _fal_inpaint(image_b64, mask_b64, prompt, negative):
    with _key_lock:
        key = _next_fal()
    if not key:
        return None
    try:
        r = httpx.post("https://fal.run/fal-ai/flux/dev/image-to-image",
                       headers={"Authorization": f"Key {key}", "Content-Type": "application/json"},
                       json={
                           "prompt": prompt, "negative_prompt": negative,
                           "image_url":  f"data:image/jpeg;base64,{image_b64}",
                           "mask_url":   f"data:image/png;base64,{mask_b64}",
                           "strength": 0.95, "num_inference_steps": 28,
                           "guidance_scale": 7.0, "output_format": "jpeg",
                       }, timeout=90)
        if r.status_code == 200:
            images = r.json().get("images", [])
            if images:
                img_r = httpx.get(images[0]["url"], timeout=30)
                if img_r.status_code == 200:
                    return base64.b64encode(img_r.content).decode()
    except Exception as e:
        logger.warning(f"fal inpaint: {e}")
    return None


def _fal_style_transfer(image_b64, prompt, strength=0.6):
    """Style transfer preserving original structure (low strength = more preserved)."""
    with _key_lock:
        key = _next_fal()
    if not key:
        return None
    try:
        r = httpx.post("https://fal.run/fal-ai/flux/dev/image-to-image",
                       headers={"Authorization": f"Key {key}", "Content-Type": "application/json"},
                       json={
                           "prompt": prompt,
                           "image_url": f"data:image/jpeg;base64,{image_b64}",
                           "strength": strength,
                           "num_inference_steps": 28,
                           "guidance_scale": 7.0,
                           "output_format": "jpeg",
                       }, timeout=90)
        if r.status_code == 200:
            images = r.json().get("images", [])
            if images:
                img_r = httpx.get(images[0]["url"], timeout=30)
                if img_r.status_code == 200:
                    return base64.b64encode(img_r.content).decode()
    except Exception as e:
        logger.warning(f"Style transfer: {e}")
    return None


def _replicate_generate(prompt, negative, model="flux-schnell", width=1024, height=1024):
    with _key_lock:
        token = _next_replicate()
    if not token:
        return None
    model_id = REPLICATE_MODELS.get(model, REPLICATE_MODELS["flux-schnell"])
    try:
        r = httpx.post(f"https://api.replicate.com/v1/models/{model_id}/predictions",
                       headers={"Authorization": f"Bearer {token}",
                                "Content-Type": "application/json", "Prefer": "wait"},
                       json={"input": {
                           "prompt": prompt, "negative_prompt": negative,
                           "width": width, "height": height,
                           "num_outputs": 1, "output_format": "jpg",
                           "disable_safety_checker": True,
                       }}, timeout=90)
        if r.status_code == 201:
            output = r.json().get("output", [])
            if output:
                url = output[0] if isinstance(output, list) else output
                img_r = httpx.get(url, timeout=30)
                if img_r.status_code == 200:
                    return base64.b64encode(img_r.content).decode()
    except Exception as e:
        logger.warning(f"Replicate: {e}")
    return None


def _wisdom_space_generate(prompt, negative, seed=None):
    """
    Free, keyless image generation via the self-hosted SDXL-Turbo model
    on WISDOM's own HF Space (ZeroGPU) — see app.py, api_name="generate_image".
    Quality trade-off vs. FAL/Replicate/Stability: SDXL-Turbo runs in
    1-4 inference steps for ZeroGPU's time budget, noticeably behind
    Flux/Ideogram on prompt adherence and text-in-image — this is the
    free tier, not a silent swap for paid quality.
    """
    space_url = os.environ.get("HF_SPACE_URL", "")
    if not space_url:
        return None
    try:
        import base64, io
        from gradio_client import Client
        client = Client(space_url)
        result = client.predict(
            prompt, 2, seed if seed is not None else -1,
            api_name="/generate_image",
        )
        # gradio_client returns a local filepath for Image-type outputs
        with open(result, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception as e:
        logger.warning(f"WISDOM Space image gen failed: {e}")
        return None


def _hf_generate(prompt, negative, model="flux-schnell"):
    model_id = HF_MODELS.get(model, HF_MODELS["flux-schnell"])
    with _key_lock:
        token = _next_hf()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        # HF's old api-inference.huggingface.co legacy endpoint is deprecated —
        # same root cause that broke the chat model (Luckylobster/wisdom_ai
        # 400-ing with "Model not supported by provider hf-inference"). Current
        # HF Inference Providers routing goes through router.huggingface.co.
        r = httpx.post(f"https://router.huggingface.co/hf-inference/models/{model_id}",
                       headers=headers,
                       json={"inputs": prompt, "negative_prompt": negative,
                             "parameters": {"width": 1024, "height": 1024}},
                       timeout=120)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            return base64.b64encode(r.content).decode()
        elif r.status_code != 200:
            logger.warning(f"HuggingFace image gen HTTP {r.status_code}: {r.text[:200]}")
    except Exception as e:
        logger.warning(f"HuggingFace: {e}")
    return None


def _stability_generate(prompt, negative, width=1024, height=1024):
    with _key_lock:
        key = _next_stability()
    if not key:
        return None
    try:
        r = httpx.post("https://api.stability.ai/v2beta/stable-image/generate/core",
                       headers={"Authorization": f"Bearer {key}", "Accept": "image/*"},
                       files={"none": ""},
                       data={"prompt": prompt, "negative_prompt": negative,
                             "aspect_ratio": "1:1", "output_format": "jpeg"},
                       timeout=60)
        if r.status_code == 200:
            return base64.b64encode(r.content).decode()
    except Exception as e:
        logger.warning(f"Stability AI: {e}")
    return None


# -- Mask generation for inpainting ------------------------------------------

def generate_edit_mask(image_b64: str, instruction: str) -> Optional[str]:
    if not GROQ_KEY:
        return None
    try:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"},
            json={
                "model": "meta-llama/llama-4-scout-17b-16e-instruct",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    {"type": "text", "text": (
                        f"I want to: {instruction}\n"
                        "Find the bounding box of the area to change.\n"
                        "Respond ONLY in JSON with percentage values:\n"
                        '{"x_pct":10,"y_pct":20,"w_pct":30,"h_pct":40}'
                    )},
                ]}],
                "max_tokens": 80, "temperature": 0.1,
            },
            timeout=15,
        )
        if r.status_code == 200:
            raw = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                try:
                    from PIL import Image as _Img, ImageDraw as _Draw
                    img = _Img.open(io.BytesIO(base64.b64decode(image_b64)))
                    w, h = img.size
                    mask = _Img.new("L", (w, h), 0)
                    draw = _Draw.Draw(mask)
                    pad  = 24
                    x1 = max(0, int(w * data["x_pct"] / 100) - pad)
                    y1 = max(0, int(h * data["y_pct"] / 100) - pad)
                    x2 = min(w, int(w * (data["x_pct"] + data["w_pct"]) / 100) + pad)
                    y2 = min(h, int(h * (data["y_pct"] + data["h_pct"]) / 100) + pad)
                    draw.rectangle([x1, y1, x2, y2], fill=255)
                    buf = io.BytesIO()
                    mask.save(buf, format="PNG")
                    return base64.b64encode(buf.getvalue()).decode()
                except ImportError:
                    logger.warning("pip install Pillow for precise inpainting")
    except Exception as e:
        logger.debug(f"Mask gen: {e}")
    return None


# -- Upscaling ----------------------------------------------------------------

def upscale_image(image_b64: str, scale: int = 4) -> Optional[str]:
    with _key_lock:
        key = _next_fal()
    if not key:
        return None
    try:
        r = httpx.post("https://fal.run/fal-ai/real-esrgan",
                       headers={"Authorization": f"Key {key}", "Content-Type": "application/json"},
                       json={"image_url": f"data:image/jpeg;base64,{image_b64}",
                             "scale": scale, "face_enhance": True},
                       timeout=60)
        if r.status_code == 200:
            url = r.json().get("image", {}).get("url", "")
            if url:
                img_r = httpx.get(url, timeout=30)
                return base64.b64encode(img_r.content).decode()
    except Exception as e:
        logger.debug(f"Upscale: {e}")
    return None


# -- Core generation ----------------------------------------------------------

def _generate_one(positive, negative, model, width, height, steps, cfg, seed, idx):
    t0 = time.time()
    image_b64 = None
    provider  = "none"

    # Use Ideogram for design types (handles text correctly)
    if model == "ideogram" and _FAL_KEYS:
        image_b64 = _fal_ideogram(positive, negative, width, height)
        if image_b64:
            provider = "ideogram/fal"

    if not image_b64 and _FAL_KEYS:
        image_b64 = _fal_generate(positive, negative, model, width, height, steps, cfg,
                                   seed + idx if seed is not None else None)
        if image_b64:
            provider = "fal.ai"

    if not image_b64 and _REPLICATE_TOKENS:
        image_b64 = _replicate_generate(positive, negative, model, width, height)
        if image_b64:
            provider = "replicate"

    if not image_b64 and _STABILITY_KEYS:
        image_b64 = _stability_generate(positive, negative, width, height)
        if image_b64:
            provider = "stability"

    if not image_b64:
        image_b64 = _wisdom_space_generate(positive, negative, seed + idx if seed is not None else None)
        if image_b64:
            provider = "wisdom-space (free, self-hosted SDXL-Turbo)"

    if not image_b64:
        image_b64 = _hf_generate(positive, negative)
        if image_b64:
            provider = "huggingface"

    return {
        "index":     idx,
        "success":   image_b64 is not None,
        "image_b64": image_b64,
        "provider":  provider,
        "elapsed_s": round(time.time() - t0, 1),
    }


# -- Public API ---------------------------------------------------------------

def generate(
    user_prompt: str,
    style:       Optional[str] = None,
    width:       int  = 1024,
    height:      int  = 1024,
    quality:     str  = "high",
    count:       int  = 1,
    seed:        Optional[int] = None,
) -> dict:
    """Generate one or multiple images in parallel."""
    count = max(1, min(count, 10))
    if not style:
        style = detect_style(user_prompt)

    profile  = STYLE_PROFILES.get(style, STYLE_PROFILES["general"])
    enhanced = enhance_prompt(user_prompt, style)
    positive = enhanced["positive"]
    negative = enhanced["negative"]
    title    = enhanced.get("title", user_prompt[:60])

    if quality == "fast":
        model, steps, cfg = "flux-schnell", 4, 3.0
    elif quality == "ultra":
        model, steps, cfg = "flux-pro", 30, profile.get("cfg", 3.5)
    else:
        model  = profile.get("model", "flux-dev")
        steps  = profile.get("steps", 20)
        cfg    = profile.get("cfg", 3.5)

    logger.info(f"Generating {count}x image: style={style} model={model} {width}x{height}")

    results = [None] * count
    with ThreadPoolExecutor(max_workers=min(count, 6)) as pool:
        future_map = {
            pool.submit(_generate_one, positive, negative, model,
                        width, height, steps, cfg, seed, i): i
            for i in range(count)
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                results[idx] = {"index": idx, "success": False, "error": str(e)}

    succeeded = sum(1 for r in results if r and r.get("success"))

    return {
        "success":     succeeded > 0,
        "images":      results,
        "total":       count,
        "succeeded":   succeeded,
        "prompt_used": positive,
        "negative":    negative,
        "style":       style,
        "title":       title,
        "width":       width,
        "height":      height,
        "quality":     quality,
    }


def edit(image_b64: str, instruction: str, style: Optional[str] = None) -> dict:
    """Edit image -- only modifies the specified area."""
    logger.info(f"Editing: {instruction}")
    mask_b64 = generate_edit_mask(image_b64, instruction)
    if not style:
        style = detect_style(instruction)
    enhanced = enhance_prompt(instruction, style,
                               "Local edit. Everything else must remain unchanged.")
    if mask_b64 and _FAL_KEYS:
        result_b64 = _fal_inpaint(image_b64, mask_b64, enhanced["positive"], enhanced["negative"])
        if result_b64:
            return {"success": True, "image_b64": result_b64,
                    "area_edited": enhanced.get("title", instruction),
                    "method": "inpainting"}

    result = generate(instruction, style=style, quality="high", count=1)
    if result["succeeded"] > 0:
        return {"success": True, "image_b64": result["images"][0]["image_b64"],
                "area_edited": "full image", "method": "full_regeneration"}

    return {"success": False, "error": "Edit failed -- check FAL_KEY in .env"}


def style_transfer(
    image_b64:   str,
    target_style: str,
    preserve_identity: bool = True,
    strength: Optional[float] = None,
) -> dict:
    """
    Convert image to target style while preserving the subject/person.
    preserve_identity=True uses lower strength (0.55) to keep the person recognisable.
    strength overrides the computed default if provided (0.1-1.0).
    """
    profile  = STYLE_PROFILES.get(target_style, STYLE_PROFILES["anime"])
    if strength is None:
        strength = 0.55 if preserve_identity else 0.80
    strength = max(0.1, min(1.0, strength))

    style_prompts = {
        "ghibli":     "Studio Ghibli style, Hayao Miyazaki animation, soft watercolor, gentle warm lighting, hand-painted look",
        "anime":      "high quality anime style, detailed linework, vivid colors, Studio quality",
        "painting":   "oil painting, impressionist style, visible brushstrokes, artistic, museum quality",
        "watercolor": "delicate watercolor painting, soft washes, translucent colors",
        "pencil":     "detailed pencil sketch, graphite drawing, hatching and shading",
        "3d":         "3D render, pixar style, subsurface scattering, cinematic lighting",
        "concept":    "concept art, digital painting, ArtStation quality, cinematic",
    }

    prompt = style_prompts.get(target_style,
             f"{target_style} art style, high quality, masterpiece") + ", " + profile.get("suffix", "")

    result_b64 = None
    if _FAL_KEYS:
        result_b64 = _fal_style_transfer(image_b64, prompt, strength=strength)

    if not result_b64:
        return {"success": False, "error": "Style transfer needs FAL_KEY in .env"}

    return {
        "success":      True,
        "image_b64":    result_b64,
        "style":        target_style,
        "strength":     strength,
        "prompt_used":  prompt,
        "identity_preserved": preserve_identity,
    }


# -- Request detection --------------------------------------------------------

IMAGE_GENERATE_SIGNALS = [
    "generate", "create an image", "make an image", "draw", "paint", "illustrate",
    "design", "show me", "visualise", "visualize", "image of", "picture of",
    "photo of", "artwork of", "tasveer", "tasveer banao", "photo banao",
    "image banao", "draw karo", "bana do", "create karo", "make karo",
    "logo banao", "poster banao", "banner banao", "make a logo", "create a logo",
    "make a poster", "design a poster", "make a banner",
]
IMAGE_EDIT_SIGNALS = [
    "add", "remove", "delete", "change", "replace", "edit", "put", "take out",
    "modify", "fix", "adjust", "in this image", "in this photo", "this image",
    "ghibli karo", "anime mein", "convert to", "make it look like",
]

def is_image_request(message: str) -> tuple:
    m = message.lower()
    if any(s in m for s in IMAGE_EDIT_SIGNALS) and any(
        w in m for w in ["image", "photo", "picture", "tasveer", "this"]
    ):
        return True, "edit"
    if any(s in m for s in IMAGE_GENERATE_SIGNALS):
        return True, "generate"
    return False, ""

def extract_count(message: str) -> int:
    m = re.search(r"\b(\d+)\s*(?:image|photo|picture|tasveer)s?\b", message.lower())
    return min(int(m.group(1)), 10) if m else 1

def provider_status() -> dict:
    return {
        "fal_ai":      {"configured": bool(_FAL_KEYS),       "keys": len(_FAL_KEYS)},
        "replicate":   {"configured": bool(_REPLICATE_TOKENS),"keys": len(_REPLICATE_TOKENS)},
        "huggingface": {"configured": True,                   "keys": len(_HF_TOKENS)},
        "stability":   {"configured": bool(_STABILITY_KEYS),  "keys": len(_STABILITY_KEYS)},
        "styles":      ALL_STYLES,
    }
