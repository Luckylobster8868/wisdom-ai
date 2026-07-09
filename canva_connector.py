"""
Wisdom AI -- Canva Connector (PKCE-compliant)
==============================================
Implements OAuth 2.0 with PKCE (S256) as required by Canva Connect API.

Flow:
  1. GET /canva/auth  ->  generates code_verifier + code_challenge,
                          redirects to Canva OAuth page
  2. User approves in Canva
  3. Canva redirects to /canva/callback?code=xxx
  4. We exchange code + code_verifier for access_token
  5. Token saved to .env automatically
  6. All future pushes work until token expires
"""

from __future__ import annotations

import os
import io
import json
import base64
import hashlib
import secrets
import time
import httpx
from monitoring.logger import get_logger

logger = get_logger("sentient.canva")

# ── Config ──────────────────────────────────────────────────────────────────
CANVA_CLIENT_ID     = os.getenv("CANVA_CLIENT_ID",     "")
CANVA_CLIENT_SECRET = os.getenv("CANVA_CLIENT_SECRET", "")
CANVA_ACCESS_TOKEN  = os.getenv("CANVA_ACCESS_TOKEN",  "")

CANVA_API       = "https://api.canva.com/rest/v1"
CANVA_AUTH_URL  = "https://www.canva.com/api/oauth/authorize"
CANVA_TOKEN_URL = "https://www.canva.com/api/oauth/token"

REDIRECT_URI = "http://127.0.0.1:8765/canva/callback"

# Scopes visible in your Canva portal (asset rw + design content rw + design meta r)
SCOPES = "asset:read asset:write design:content:read design:content:write design:meta:read"

# In-memory PKCE state (lives for the duration of one auth session)
_pkce_state: dict = {}   # {state_token: code_verifier}

# ── Design size presets ──────────────────────────────────────────────────────
DESIGN_SIZES = {
    "poster":       {"width": 794,  "height": 1123, "label": "A4 Portrait"},
    "banner":       {"width": 1500, "height": 500,  "label": "Wide Banner"},
    "backdrop":     {"width": 1920, "height": 1080, "label": "Full HD"},
    "logo":         {"width": 500,  "height": 500,  "label": "Logo Square"},
    "invitation":   {"width": 559,  "height": 794,  "label": "A5 Invitation"},
    "instagram":    {"width": 1080, "height": 1080, "label": "Instagram Square"},
    "presentation": {"width": 1920, "height": 1080, "label": "Presentation"},
    "facebook":     {"width": 1200, "height": 630,  "label": "Facebook Cover"},
    "linkedin":     {"width": 1584, "height": 396,  "label": "LinkedIn Banner"},
    "certificate":  {"width": 1123, "height": 794,  "label": "Certificate Landscape"},
    "flyer":        {"width": 794,  "height": 1123, "label": "A4 Flyer"},
    "square":       {"width": 1080, "height": 1080, "label": "Square"},
}


# ── PKCE helpers ─────────────────────────────────────────────────────────────

def _pkce_pair() -> tuple[str, str]:
    """
    Generate (code_verifier, code_challenge) for PKCE S256.
    code_verifier  = 96-char URL-safe random string
    code_challenge = BASE64URL(SHA256(code_verifier)) without padding
    """
    verifier  = secrets.token_urlsafe(72)          # 96 URL-safe chars
    digest    = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


def _url_encode(params: dict) -> str:
    import urllib.parse
    return "&".join(f"{k}={urllib.parse.quote(str(v), safe='')}"
                    for k, v in params.items())


# ── OAuth ────────────────────────────────────────────────────────────────────

def get_auth_url() -> str:
    """
    Build the Canva OAuth URL with PKCE.
    Stores the code_verifier in memory keyed by state token.
    Returns the full authorization URL to redirect the user to.
    """
    if not CANVA_CLIENT_ID:
        return ""

    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(16)

    # Store verifier so callback can retrieve it
    _pkce_state[state] = verifier
    # Keep at most 10 pending states (prevent memory leak)
    if len(_pkce_state) > 10:
        oldest = next(iter(_pkce_state))
        del _pkce_state[oldest]

    params = {
        "response_type":         "code",
        "client_id":             CANVA_CLIENT_ID,
        "redirect_uri":          REDIRECT_URI,
        "scope":                 SCOPES,
        "state":                 state,
        "code_challenge_method": "S256",
        "code_challenge":        challenge,
    }
    return f"{CANVA_AUTH_URL}?{_url_encode(params)}"


def exchange_code_for_token(code: str, state: str = "") -> dict:
    """
    Exchange the authorization code for an access token using PKCE.
    The code_verifier is retrieved from memory using the state token.
    """
    if not CANVA_CLIENT_ID:
        return {"error": "CANVA_CLIENT_ID not set in .env"}

    # Retrieve verifier from memory
    verifier = _pkce_state.pop(state, "") if state else ""
    if not verifier:
        # Fallback: try the most recent pending verifier
        if _pkce_state:
            _, verifier = _pkce_state.popitem()
        else:
            return {"error": "PKCE code_verifier not found -- please restart the auth flow from /canva/auth"}

    payload = {
        "grant_type":    "authorization_code",
        "code":          code,
        "redirect_uri":  REDIRECT_URI,
        "client_id":     CANVA_CLIENT_ID,
        "code_verifier": verifier,
    }

    # Canva Connect API uses Basic Auth for confidential clients
    # If client_secret is provided, include it
    auth = None
    if CANVA_CLIENT_SECRET:
        import base64 as _b64
        creds = _b64.b64encode(
            f"{CANVA_CLIENT_ID}:{CANVA_CLIENT_SECRET}".encode()
        ).decode()
        auth = {"Authorization": f"Basic {creds}"}

    try:
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        if auth:
            headers.update(auth)

        r = httpx.post(
            CANVA_TOKEN_URL,
            content=_url_encode(payload).encode(),
            headers=headers,
            timeout=20,
        )

        if r.status_code == 200:
            data  = r.json()
            token = data.get("access_token", "")
            if token:
                _save_token_to_env(token)
                os.environ["CANVA_ACCESS_TOKEN"] = token
                global CANVA_ACCESS_TOKEN
                CANVA_ACCESS_TOKEN = token
                logger.info("Canva access token saved")
            return data

        logger.warning(f"Canva token exchange {r.status_code}: {r.text[:200]}")
        return {"error": f"Token exchange failed ({r.status_code}): {r.text[:120]}"}

    except Exception as e:
        logger.error(f"Canva token exchange: {e}")
        return {"error": str(e)}


def _save_token_to_env(token: str) -> None:
    """Update CANVA_ACCESS_TOKEN in the .env file."""
    # Try both common locations
    for env_path in [
        os.path.join(os.path.dirname(__file__), ".env"),
        os.path.join(os.path.dirname(__file__), "..", ".env"),
    ]:
        if os.path.exists(env_path):
            with open(env_path, "r") as f:
                lines = f.readlines()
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
            logger.info(f"Token saved to {env_path}")
            return
    logger.warning("Could not find .env file to save token")


def _get_token() -> str:
    return os.getenv("CANVA_ACCESS_TOKEN", "") or CANVA_ACCESS_TOKEN


def _auth_headers() -> dict:
    return {
        "Authorization": f"Bearer {_get_token()}",
        "Content-Type":  "application/json",
    }


# ── Asset upload ─────────────────────────────────────────────────────────────

def upload_image(
    image_b64: str,
    name:      str = "Wisdom AI Generated",
    mime_type: str = "image/jpeg",
) -> dict:
    """Upload a base64 image to the Canva asset library."""
    token = _get_token()
    if not token:
        return {"success": False,
                "error": "Not authenticated -- visit http://127.0.0.1:8765/canva/auth first"}
    try:
        img_bytes = base64.b64decode(image_b64)
        metadata  = json.dumps({
            "name_base64": base64.b64encode(name.encode()).decode(),
            "mime_type":   mime_type,
        })

        r = httpx.post(
            f"{CANVA_API}/asset-uploads",
            headers={**_auth_headers(), "Asset-Upload-Metadata": metadata},
            content=img_bytes,
            timeout=90,
        )

        if r.status_code not in (200, 201):
            return {"success": False,
                    "error": f"Upload failed {r.status_code}: {r.text[:120]}"}

        job_id = r.json().get("job", {}).get("id", "")

        # Poll for upload completion (max 30s)
        for _ in range(30):
            time.sleep(1)
            sr = httpx.get(f"{CANVA_API}/asset-uploads/{job_id}",
                           headers=_auth_headers(), timeout=15)
            if sr.status_code == 200:
                job = sr.json().get("job", {})
                if job.get("status") == "success":
                    asset = job.get("asset", {})
                    logger.info(f"Asset uploaded: {asset.get('id')}")
                    return {"success": True, "asset_id": asset.get("id", ""), "name": name}
                if job.get("status") == "failed":
                    return {"success": False, "error": "Canva rejected the upload"}

        return {"success": False, "error": "Upload timed out (30s)"}

    except Exception as e:
        return {"success": False, "error": str(e)}


# ── Design creation ───────────────────────────────────────────────────────────

def create_design_with_background(
    asset_id:    str,
    design_type: str = "poster",
    title:       str = "Wisdom AI Design",
) -> dict:
    """Create a new Canva design using the uploaded asset as background."""
    if not _get_token():
        return {"success": False, "error": "Not authenticated"}

    size = DESIGN_SIZES.get(design_type, DESIGN_SIZES["poster"])
    try:
        r = httpx.post(
            f"{CANVA_API}/designs",
            headers=_auth_headers(),
            json={
                "design_type": {"type": "custom",
                                "width": size["width"],
                                "height": size["height"]},
                "title":    title,
                "asset_id": asset_id,
            },
            timeout=20,
        )
        if r.status_code in (200, 201):
            data      = r.json().get("design", {})
            design_id = data.get("id", "")
            edit_url  = data.get("urls", {}).get("edit_url",
                        f"https://www.canva.com/design/{design_id}/edit")
            return {"success": True, "design_id": design_id,
                    "edit_url": edit_url, "size": size}
        return {"success": False,
                "error": f"Design creation failed {r.status_code}: {r.text[:120]}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── Full push flow ────────────────────────────────────────────────────────────

def push_to_canva(
    image_b64:   str,
    design_type: str = "poster",
    title:       str = "Wisdom AI Design",
) -> dict:
    """Upload image + create Canva design in one call. Returns edit_url."""
    upload = upload_image(image_b64, name=title)
    if not upload["success"]:
        return upload

    design = create_design_with_background(upload["asset_id"], design_type, title)
    if not design["success"]:
        return {**design, "asset_id": upload["asset_id"]}

    return {
        "success":   True,
        "edit_url":  design["edit_url"],
        "design_id": design["design_id"],
        "asset_id":  upload["asset_id"],
        "size":      design.get("size", {}),
        "message":   "Design ready! Click edit_url to open in Canva and add text, logos, QR codes.",
    }


# ── Status helpers ────────────────────────────────────────────────────────────

def is_connected() -> bool:
    return bool(_get_token()) and bool(CANVA_CLIENT_ID)


def get_canva_import_url(design_type: str = "poster") -> str:
    """Fallback: open Canva at the right canvas size (no auth needed)."""
    s = DESIGN_SIZES.get(design_type, DESIGN_SIZES["poster"])
    return f"https://www.canva.com/design/new?size={s['width']}x{s['height']}&units=px"


def connection_status() -> dict:
    token = bool(_get_token())
    cid   = bool(CANVA_CLIENT_ID)
    csc   = bool(CANVA_CLIENT_SECRET)

    if token and cid:
        try:
            r = httpx.get(f"{CANVA_API}/users/me",
                          headers=_auth_headers(), timeout=8)
            if r.status_code == 200:
                user = r.json().get("user", {})
                return {"connected": True, "user_id": user.get("id", ""),
                        "has_token": True, "has_creds": cid and csc}
        except Exception:
            pass

    return {
        "connected":    False,
        "has_token":    token,
        "has_creds":    cid and csc,
        "setup_url":    "http://127.0.0.1:8765/canva/auth",
        "instructions": [
            "1. Make sure wisdom_agent.py is running",
            "2. Open http://127.0.0.1:8765/canva/auth in your browser",
            "3. Log in to Canva and click Allow",
            "4. You will see 'Canva Connected!' -- done",
        ],
    }
