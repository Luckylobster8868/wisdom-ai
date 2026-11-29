"""Owner-only browser session for actions that control a registered device."""

import hashlib
import hmac
import os
import time

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

router = APIRouter()
DEVICE_CONTROL_COOKIE = "wisdom_device_control"
DEVICE_CONTROL_TTL_SECONDS = 8 * 60 * 60


class DeviceControlLogin(BaseModel):
    key: str = Field(..., min_length=1, max_length=1024)


def _control_key() -> str:
    return os.getenv("DEVICE_CONTROL_KEY", "").strip()


def _session_token(now: int | None = None) -> str:
    key = _control_key()
    if not key:
        raise HTTPException(
            status_code=503,
            detail="Device control login is disabled: configure DEVICE_CONTROL_KEY.",
        )
    expires = int(time.time() if now is None else now) + DEVICE_CONTROL_TTL_SECONDS
    payload = str(expires)
    signature = hmac.new(
        key.encode("utf-8"),
        f"wisdom-device-control:{payload}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload}.{signature}"


def _valid_session(token: str, now: int | None = None) -> bool:
    key = _control_key()
    if not key or not token or "." not in token:
        return False
    payload, signature = token.split(".", 1)
    if not payload.isdigit() or len(signature) != 64:
        return False
    expires = int(payload)
    current = int(time.time() if now is None else now)
    if expires <= current or expires > current + DEVICE_CONTROL_TTL_SECONDS:
        return False
    expected = hmac.new(
        key.encode("utf-8"),
        f"wisdom-device-control:{payload}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(signature, expected)


def require_device_control(
    request: Request,
    x_device_control_secret: str = "",
) -> None:
    """Allow a signed owner browser session or the local agent process only."""
    if _valid_session(request.cookies.get(DEVICE_CONTROL_COOKIE, "")):
        return
    expected = os.getenv("WISDOM_AGENT_SECRET", "").strip()
    if expected and x_device_control_secret and hmac.compare_digest(
        x_device_control_secret, expected
    ):
        return
    if not _control_key() and not expected:
        raise HTTPException(
            status_code=503,
            detail="Device control is disabled until owner authentication is configured.",
        )
    raise HTTPException(status_code=403, detail="Owner device-control session required.")


@router.post("/device/session")
async def create_device_control_session(
    body: DeviceControlLogin,
    request: Request,
    response: Response,
) -> dict:
    expected = _control_key()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Device control login is disabled: configure DEVICE_CONTROL_KEY.",
        )
    if not hmac.compare_digest(body.key, expected):
        raise HTTPException(status_code=403, detail="Invalid device-control key.")
    response.set_cookie(
        key=DEVICE_CONTROL_COOKIE,
        value=_session_token(),
        max_age=DEVICE_CONTROL_TTL_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )
    return {"authenticated": True, "expires_in": DEVICE_CONTROL_TTL_SECONDS}


@router.get("/device/session")
async def device_control_session_status(request: Request) -> dict:
    return {"active": _valid_session(request.cookies.get(DEVICE_CONTROL_COOKIE, ""))}


@router.delete("/device/session")
async def destroy_device_control_session(
    request: Request,
    response: Response,
) -> dict:
    response.delete_cookie(
        key=DEVICE_CONTROL_COOKIE,
        path="/",
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
    )
    return {"authenticated": False}
