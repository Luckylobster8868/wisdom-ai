"""
/transcribe  — Audio → text using Groq Whisper.

Drop-in replacement for the browser SpeechRecognition API.
Works in Brave, Firefox, Safari — any browser that supports MediaRecorder.

POST /transcribe
  Body: multipart/form-data  { audio: <blob> }
  Returns: { "transcript": "what the user said" }
"""
import os
import io
import httpx
from fastapi import APIRouter, Depends, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from backend.dependencies import require_api_auth
from monitoring.logger import get_logger
from backend.privacy import gateway as _privacy  # WISDOM_PRIVACY_PATCH

logger   = get_logger("sentient.transcribe")
router   = APIRouter(dependencies=[Depends(require_api_auth)])

GROQ_STT_URL   = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_STT_MODEL = "whisper-large-v3-turbo"   # fast + accurate, free on Groq


@router.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """
    Receive a raw audio blob from the browser MediaRecorder and return the transcript.
    Supports webm, mp4, ogg, wav — whatever MediaRecorder produces on the user's browser.
    """
    if not _privacy.external_allowed():
        raise HTTPException(status_code=403, detail="Voice audio is sent to a cloud speech service; "
                            "cloud inference is not allowed for this request (privacy policy).")
    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY not set — transcription unavailable")

    try:
        audio_bytes = await audio.read()
        if len(audio_bytes) < 1000:
            # Too short to be real speech — probably silence or a failed recording
            return JSONResponse({"transcript": "", "error": "audio_too_short"})

        # Determine file extension from content type
        content_type = audio.content_type or "audio/webm"
        ext_map = {
            "audio/webm":  "webm",
            "audio/ogg":   "ogg",
            "audio/mp4":   "mp4",
            "audio/mpeg":  "mp3",
            "audio/wav":   "wav",
            "audio/x-wav": "wav",
            "video/webm":  "webm",   # Chrome/Brave sometimes sends this MIME for audio
        }
        ext = ext_map.get(content_type.split(";")[0].strip(), "webm")
        filename = f"recording.{ext}"

        logger.info(f"Transcribing {len(audio_bytes)/1024:.1f}KB {content_type} audio")

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                GROQ_STT_URL,
                headers={"Authorization": f"Bearer {groq_key}"},
                files={"file": (filename, io.BytesIO(audio_bytes), content_type)},
                data={
                    "model":           GROQ_STT_MODEL,
                    "response_format": "json",
                    # No "language" field — let Whisper auto-detect
                    # Supports Hindi, Hinglish, English and 90+ other languages
                },
            )

        if response.status_code != 200:
            logger.warning(f"Groq STT error {response.status_code}: {response.text[:200]}")
            raise HTTPException(status_code=502, detail=f"Transcription failed: {response.text[:100]}")

        result     = response.json()
        transcript = result.get("text", "").strip()
        logger.info(f"Transcribed: '{transcript[:80]}{'...' if len(transcript)>80 else ''}'")

        return JSONResponse({"transcript": transcript})

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
