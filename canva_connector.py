"""
Wisdom AI -- Canva Connector
=============================
Pushes AI-generated images directly into Canva so you can edit
text, logos, sponsor images, QR codes, colors on top of the AI background.

Flow:
  1. Wisdom generates the background / visual with AI
  2. This connector uploads it to your Canva asset library
  3. Returns a direct link to open a new Canva design with it as background
  4. You edit text, colors, add QR code, logos in Canva (2-3 clicks)
  5. Download/share from Canva

Requires Canva Connect API credentials:
  CANVA_CLIENT_ID     -- from https://www.canva.com/developers/
  CANVA_CLIENT_SECRET -- same
  CANVA_ACCESS_TOKEN  -- user access token after OAuth (stored in .env after first auth)

Setup (one-time):
  1. Go to https://www.canva.com/developers/ and create an app
  2. Add CANVA_CLIENT_ID and CANVA_CLIENT_SECRET to your .env
  3. Visit http://localhost:8765/canva/auth to start OAuth flow
  4. Approve in Canva, token is saved automatically
  5. All future uploads work automatically

Design size support:
  poster      -> A4 Portrait (794 x 1123 px)
  banner      -> Wide banner (1500 x 500 px)
  backdrop    -> Full HD (1920 x 1080 px)
  logo        -> Square (500 x 500 px)
  invitation  -> A5 (559 x 794 px)
  instagram   -> Square (1080 x 1080 px)
  presentation-> Widescreen (1920 x 1080 px)
"""

from __future__ import annotations

import os
import io
import json
import base64
import time
import httpx
from monitoring.logger import get_logger

logger = get_logger("sentient.canva")

CANVA_CLIENT_ID     = os.getenv("CANVA_CLIENT_ID", "")
CANVA_CLIENT_SECRET = os.getenv("CANVA_CLIENT_SECRET", "")
CANVA_ACCESS_TOKEN  = os.getenv("CANVA_ACCESS_TOKEN", "")

CANVA_API       = "https://api.canva.com/rest/v1"
CANVA_AUTH_URL  = "https://www.canva.com/api/oauth/authorize"
CANVA_TOKEN_URL = "https://www.canva.com/api/oauth/token"

# Design size presets (width x height in pixels)
DESIGN_SIZES = {
    "poster":        {"width": 794,  "height": 1123, "label": "A4 Portrait"},
    "banner":        {"width": 1500, "height": 500,  "label": "Wide Banner"},
    "backdrop":      {"width": 1920, "height": 1080, "label": "Full HD"},
    "logo":          {"width": 500,  "height": 500,  "label": "Logo Square"},
    "invitation":    {"width": 559,  "height": 794,  "label": "A5 Invitation"},
    "instagram":     {"width": 1080, "height": 1080, "label": "Instagram Square"},
    "presentation":  {"width": 1920, "height": 1080, "label": "Presentation"},
    "facebook":      {"width": 1200, "height": 630,  "label": "Facebook Cover"},
    "linkedin":      {"width": 1584, "height": 396,  "label": "LinkedIn Banner"},
    "certificate":   {"width": 1123, "height": 794,  "label": "Certificate Landscape"},
    "flyer":         {"width": 794,  "height": 1123, "label": "A4 Flyer"},
    "square":        {"width": 1080, "height": 1080, "label": "Square"},
}


# -- OAuth helpers -----------------------------------------------------------

def get_auth_url(redirect_uri: str = "http://127.0.0.1:8765/canva/callback") -> str:
    """Get the Canva OAuth authorization URL."""
    if not CANVA_CLIENT_ID:
        return ""
    params = {
        "response_type": "code",
        "client_id":     CANVA_CLIENT_ID,
        "redirect_uri":  redirect_uri,
        "scope":         "asset:read asset:write design:content:read design:content:write design:meta:read",
        "state":         "wisdom_canva_auth",
    }
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    return f"{CANVA_AUTH_URL}?{qs}"


def exchange_code_for_token(
    code:         str,
    redirect_uri: str = "http://127.0.0.1:8765/canva/callback",
) -> dict:
    """Exchange OAuth code for access token. Saves to .env automatically."""
    if not CANVA_CLIENT_ID or not CANVA_CLIENT_SECRET:
        return {"error": "CANVA_CLIENT_ID or CANVA_CLIENT_SECRET not set in .env"}
    try:
        r = httpx.post(
            CANVA_TOKEN_URL,
            data={
                "grant_type":    "authorization_code",
                "code":          code,
                "redirect_uri":  redirect_uri,
                "client_id":     CANVA_CLIENT_ID,
                "client_secret": CANVA_CLIENT_SECRET,
            },
            timeout=15,
        )
        if r.status_code == 200:
            data = r.json()
            token = data.get("access_token", "")
            if token:
                # Save to .env file automatically
                _save_token_to_env(token)
                os.environ["CANVA_ACCESS_TOKEN"] = token
                global CANVA_ACCESS_TOKEN
                CANVA_ACCESS_TOKEN = token
                logger.info("Canva access token saved successfully")
            return data
        return {"error": f"Token exchange failed: {r.status_code} {r.text[:100]}"}
    except Exception as e:
        return {"error": str(e)}


def _save_token_to_env(token: str) -> None:
    """Append or update CANVA_ACCESS_TOKEN in .env file."""
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    try:
        lines = []
        if os.path.exists(env_path):
            with open(env_path, "r") as f:
                lines = f.readlines()

        # Update existing or append
        found = False
        for i, line in enumerate(lines):
            if line.startswith("CANVA_ACCESS_TOKEN="):
                lines[i] = f"CANVA_ACCESS_TOKEN={token}\n"
                found = True
                break
        if not found:
            lines.append(f"CANVA_ACCESS_TOKEN={token}\n")

        with open(env_path, "w") as f:
            f.writelines(lines)
    except Exception as e:
        logger.debug(f"Could not save token to .env: {e}")


def _get_token() -> str:
    """Get current access token (from env or module-level var)."""
    return os.getenv("CANVA_ACCESS_TOKEN", "") or CANVA_ACCESS_TOKEN


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {_get_token()}",
        "Content-Type":  "application/json",
    }


# -- Asset upload ------------------------------------------------------------

def upload_image(
    image_b64:   str,
    name:        str = "Wisdom AI Generated",
    mime_type:   str = "image/jpeg",
) -> dict:
    """
    Upload a base64 image to Canva asset library.
    Returns {"asset_id": str, "url": str, "success": bool}
    """
    token = _get_token()
    if not token:
        return {"success": False,
                "error": "Not authenticated. Visit /canva/auth to connect Canva."}

    try:
        # Step 1: Start upload job
        img_bytes = base64.b64decode(image_b64)
        img_size  = len(img_bytes)

        r = httpx.post(
            f"{CANVA_API}/asset-uploads",
            headers={**_headers(), "Asset-Upload-Metadata": json.dumps({
                "name_base64": base64.b64encode(name.encode()).decode(),
                "mime_type":   mime_type,
            })},
            content=img_bytes,
            timeout=60,
        )

        if r.status_code == 200:
            data     = r.json()
            job_id   = data.get("job", {}).get("id", "")

            # Step 2: Poll for completion
            for _ in range(20):
                time.sleep(1)
                status_r = httpx.get(
                    f"{CANVA_API}/asset-uploads/{job_id}",
                    headers=_headers(),
                    timeout=15,
                )
                if status_r.status_code == 200:
                    job_data = status_r.json().get("job", {})
                    if job_data.get("status") == "success":
                        asset = job_data.get("asset", {})
                        logger.info(f"Canva asset uploaded: {asset.get('id')}")
                        return {
                            "success":  True,
                            "asset_id": asset.get("id", ""),
                            "name":     name,
                        }
                    elif job_data.get("status") == "failed":
                        return {"success": False, "error": "Upload job failed on Canva"}

            return {"success": False, "error": "Upload timed out"}

        return {"success": False, "error": f"Upload failed: {r.status_code} {r.text[:100]}"}

    except Exception as e:
        logger.error(f"Canva upload: {e}")
        return {"success": False, "error": str(e)}


# -- Design creation ---------------------------------------------------------

def create_design_with_background(
    asset_id:    str,
    design_type: str = "poster",
    title:       str = "Wisdom AI Design",
) -> dict:
    """
    Create a new Canva design with the uploaded asset as background.
    Returns {"design_id": str, "edit_url": str, "success": bool}
    """
    token = _get_token()
    if not token:
        return {"success": False, "error": "Not authenticated"}

    size = DESIGN_SIZES.get(design_type, DESIGN_SIZES["poster"])

    try:
        r = httpx.post(
            f"{CANVA_API}/designs",
            headers=_headers(),
            json={
                "design_type": {
                    "type":   "custom",
                    "width":  size["width"],
                    "height": size["height"],
                },
                "title":  title,
                "asset_id": asset_id,   # set as background
            },
            timeout=15,
        )

        if r.status_code == 200:
            data      = r.json().get("design", {})
            design_id = data.get("id", "")
            edit_url  = data.get("urls", {}).get("edit_url", "")

            if not edit_url and design_id:
                edit_url = f"https://www.canva.com/design/{design_id}/edit"

            logger.info(f"Canva design created: {design_id}")
            return {
                "success":   True,
                "design_id": design_id,
                "edit_url":  edit_url,
                "size":      size,
            }

        return {"success": False, "error": f"Design creation failed: {r.status_code} {r.text[:100]}"}

    except Exception as e:
        logger.error(f"Canva design: {e}")
        return {"success": False, "error": str(e)}


# -- Main function: upload + create design -----------------------------------

def push_to_canva(
    image_b64:   str,
    design_type: str = "poster",
    title:       str = "Wisdom AI Design",
) -> dict:
    """
    Full flow: upload image -> create Canva design -> return edit URL.
    One call to push any AI-generated image to Canva for further editing.

    Returns:
        {"success": True, "edit_url": "...", "design_id": "...", "asset_id": "..."}
    """
    # Upload image asset
    upload = upload_image(image_b64, name=title)
    if not upload["success"]:
        return upload

    asset_id = upload["asset_id"]

    # Create design with it as background
    design = create_design_with_background(asset_id, design_type, title)
    if not design["success"]:
        return {**design, "asset_id": asset_id}

    return {
        "success":   True,
        "edit_url":  design["edit_url"],
        "design_id": design["design_id"],
        "asset_id":  asset_id,
        "size":      design.get("size", {}),
        "message":   f"Design ready in Canva! Click edit_url to open and add your text, logos, QR codes.",
    }


# -- No-auth fallback: generate Canva import URL ----------------------------

def get_canva_import_url(design_type: str = "poster") -> str:
    """
    Generate a Canva URL that opens the right design size.
    User manually uploads the downloaded image as background.
    Works without any API credentials.
    """
    size     = DESIGN_SIZES.get(design_type, DESIGN_SIZES["poster"])
    w, h     = size["width"], size["height"]
    # Canva custom size URL
    return f"https://www.canva.com/design/new?size={w}x{h}&units=px"


def is_connected() -> bool:
    """Check if Canva is authenticated and connected."""
    return bool(_get_token()) and bool(CANVA_CLIENT_ID)


def connection_status() -> dict:
    """Full status check for the /canva/status endpoint."""
    token     = bool(_get_token())
    client_id = bool(CANVA_CLIENT_ID)
    client_sc = bool(CANVA_CLIENT_SECRET)

    if token and client_id:
        # Quick API test
        try:
            r = httpx.get(f"{CANVA_API}/users/me", headers=_headers(), timeout=8)
            if r.status_code == 200:
                user = r.json().get("user", {})
                return {
                    "connected":   True,
                    "user_id":     user.get("id", ""),
                    "has_token":   True,
                    "has_creds":   client_id and client_sc,
                }
        except Exception:
            pass

    return {
        "connected":    False,
        "has_token":    token,
        "has_creds":    client_id and client_sc,
        "setup_url":    "/canva/auth",
        "instructions": [
            "1. Go to https://www.canva.com/developers/ and create an app",
            "2. Add CANVA_CLIENT_ID and CANVA_CLIENT_SECRET to your .env",
            "3. Restart wisdom_agent.py",
            "4. Visit http://localhost:8765/canva/auth to authorize",
            "5. Done -- images push directly to Canva",
        ],
    }
