"""
SENTIENT AI v2 — Multimodal Processor
=======================================
Handles everything that's not plain text:
  - Images (JPEG, PNG, WebP, GIF)
  - Documents (PDF text extraction)
  - URLs (web page content extraction)
  - Audio transcription (via Groq Whisper — free)

How it works:
  1. User sends message + attachment (image/pdf/url)
  2. MultimodalProcessor detects content type
  3. Extracts text/description from non-text content
  4. Injects result into the prompt for the AI

For images:
  → Sends directly to Gemini vision model (free, fast)
  → Returns natural language description + extracted text (OCR)

For PDFs:
  → Extracts text content using PyPDF2 (no OCR needed)
  → Chunks if too long

For URLs:
  → Fetches page content
  → Extracts clean text (strips HTML, ads, nav)

For audio:
  → Transcribes via Groq Whisper (free, 25MB limit)
"""

import re
import base64
import io
from typing import Optional
from dataclasses import dataclass
from enum import Enum

import requests

from backend.providers.router import get_router
from monitoring.logger import get_logger

logger = get_logger("sentient.multimodal")


class ContentType(str, Enum):
    TEXT  = "text"
    IMAGE = "image"
    PDF   = "pdf"
    URL   = "url"
    AUDIO = "audio"


@dataclass
class ProcessedContent:
    """Result of multimodal processing."""
    content_type: ContentType
    text:         str         # Extracted/described text
    original:     str         # Original input (url or filename)
    success:      bool
    error:        str = ""


class MultimodalProcessor:
    """
    Processes non-text inputs into text that the AI can use.
    """

    SUPPORTED_IMAGE_TYPES = {
        "image/jpeg": ".jpg",
        "image/png":  ".png",
        "image/webp": ".webp",
        "image/gif":  ".gif",
    }

    def __init__(self):
        self.router = get_router()

    # ── Image processing ──────────────────────────────────────────────────────
    def process_image(
        self,
        image_bytes: bytes,
        mime_type:   str   = "image/jpeg",
        user_question: str = "What is in this image? Describe it in detail.",
    ) -> ProcessedContent:
        """
        Send image to vision model and get description.
        Uses Gemini 1.5 Flash (free) automatically.
        """
        if not image_bytes:
            return ProcessedContent(
                content_type=ContentType.IMAGE, text="", original="",
                success=False, error="Empty image data")

        try:
            description = self.router.generate_with_image(
                prompt      = user_question,
                image_bytes = image_bytes,
                mime_type   = mime_type,
                task_type   = "vision",
            )
            logger.info(f"Image processed: {len(image_bytes)} bytes → {len(description)} chars")
            return ProcessedContent(
                content_type = ContentType.IMAGE,
                text         = description,
                original     = f"image ({mime_type}, {len(image_bytes)//1024}KB)",
                success      = bool(description),
                error        = "" if description else "Vision model returned empty response",
            )
        except Exception as e:
            logger.error(f"Image processing failed: {e}")
            return ProcessedContent(
                content_type=ContentType.IMAGE, text="", original="image",
                success=False, error=str(e))

    def process_image_base64(
        self,
        b64_data:      str,
        mime_type:     str = "image/jpeg",
        user_question: str = "What is in this image? Describe it in detail.",
    ) -> ProcessedContent:
        """Process base64-encoded image (from API/frontend upload)."""
        try:
            # Strip data URL prefix if present
            if "," in b64_data:
                header, b64_data = b64_data.split(",", 1)
                # Extract mime type from header if available
                m = re.search(r'data:([^;]+)', header)
                if m:
                    mime_type = m.group(1)
            image_bytes = base64.b64decode(b64_data)
            return self.process_image(image_bytes, mime_type, user_question)
        except Exception as e:
            return ProcessedContent(
                content_type=ContentType.IMAGE, text="", original="base64_image",
                success=False, error=f"Base64 decode failed: {e}")

    # ── PDF processing ────────────────────────────────────────────────────────
    def process_pdf(
        self,
        pdf_bytes: bytes,
        max_chars: int = 8000,
    ) -> ProcessedContent:
        """Extract text from PDF. No OCR — text-based PDFs only."""
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            pages  = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append(f"[Page {i+1}]\n{text.strip()}")
                if sum(len(p) for p in pages) > max_chars:
                    break

            full_text = "\n\n".join(pages)[:max_chars]
            if not full_text:
                return ProcessedContent(
                    content_type=ContentType.PDF, text="",
                    original=f"pdf ({len(pdf_bytes)//1024}KB)",
                    success=False, error="No extractable text found (scanned PDF?)")

            logger.info(f"PDF processed: {len(reader.pages)} pages, {len(full_text)} chars")
            return ProcessedContent(
                content_type = ContentType.PDF,
                text         = full_text,
                original     = f"pdf ({len(reader.pages)} pages)",
                success      = True,
            )
        except ImportError:
            return ProcessedContent(
                content_type=ContentType.PDF, text="", original="pdf",
                success=False, error="PyPDF2 not installed. Run: pip install PyPDF2")
        except Exception as e:
            return ProcessedContent(
                content_type=ContentType.PDF, text="", original="pdf",
                success=False, error=str(e))

    # ── URL processing ────────────────────────────────────────────────────────
    def process_url(
        self,
        url:       str,
        max_chars: int = 6000,
    ) -> ProcessedContent:
        """
        Fetch and extract clean text from a web URL.
        Strips HTML tags, navigation, ads, scripts.
        """
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; SENTIENT-AI/2.0)",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            }
            from backend.agent_client import safe_public_get
            r = safe_public_get(url, headers=headers, timeout_sec=15)
            r.raise_for_status()

            # Extract text from HTML
            html  = r.text
            title = re.search(r'<title[^>]*>([^<]+)</title>', html, re.I)
            title = title.group(1).strip() if title else url

            # Remove script, style, nav elements
            html = re.sub(r'<(script|style|nav|footer|header|aside)[^>]*>.*?</\1>', '', html, flags=re.DOTALL | re.I)
            # Remove HTML tags
            text = re.sub(r'<[^>]+>', ' ', html)
            # Clean whitespace
            text = re.sub(r'&[a-z]+;', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()

            clean = f"Title: {title}\nURL: {url}\n\nContent:\n{text[:max_chars]}"
            logger.info(f"URL processed: {url} → {len(clean)} chars")

            return ProcessedContent(
                content_type = ContentType.URL,
                text         = clean,
                original     = url,
                success      = True,
            )
        except requests.RequestException as e:
            return ProcessedContent(
                content_type=ContentType.URL, text="", original=url,
                success=False, error=f"Failed to fetch URL: {e}")
        except Exception as e:
            return ProcessedContent(
                content_type=ContentType.URL, text="", original=url,
                success=False, error=str(e))

    # ── Audio transcription ───────────────────────────────────────────────────
    def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename:    str = "audio.mp3",
    ) -> ProcessedContent:
        """
        Transcribe audio using Groq Whisper (free, 25MB limit, fast).
        Supported: mp3, mp4, wav, webm, ogg, flac
        """
        import os
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            return ProcessedContent(
                content_type=ContentType.AUDIO, text="", original=filename,
                success=False, error="GROQ_API_KEY required for transcription")

        try:
            files   = {"file": (filename, audio_bytes, "audio/mpeg")}
            data    = {"model": "whisper-large-v3-turbo", "response_format": "text"}
            headers = {"Authorization": f"Bearer {api_key}"}

            r = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers=headers, files=files, data=data, timeout=60)
            r.raise_for_status()
            transcript = r.text.strip()

            logger.info(f"Audio transcribed: {len(audio_bytes)//1024}KB → {len(transcript)} chars")
            return ProcessedContent(
                content_type = ContentType.AUDIO,
                text         = transcript,
                original     = filename,
                success      = True,
            )
        except Exception as e:
            return ProcessedContent(
                content_type=ContentType.AUDIO, text="", original=filename,
                success=False, error=str(e))

    # ── Auto-detect and process ───────────────────────────────────────────────
    def detect_and_process(
        self,
        data:        bytes | str,
        hint:        str = "",   # "image", "pdf", "url", "audio"
        filename:    str = "",
        question:    str = "",
    ) -> ProcessedContent:
        """
        Auto-detect content type and process accordingly.
        Pass hint for faster detection.
        """
        # URL detection
        if hint == "url" or (isinstance(data, str) and data.startswith(("http://", "https://"))):
            return self.process_url(str(data))

        # Base64 image
        if hint == "image" or (isinstance(data, str) and data.startswith("data:image")):
            return self.process_image_base64(str(data), user_question=question or "Describe this image.")

        if isinstance(data, bytes):
            # PDF magic bytes
            if data[:4] == b'%PDF' or hint == "pdf":
                return self.process_pdf(data)
            # Image magic bytes
            if data[:3] in (b'\xff\xd8\xff', b'\x89PN', b'GIF') or hint == "image":
                mime = "image/jpeg"
                if data[:8] == b'\x89PNG\r\n\x1a\n': mime = "image/png"
                if data[:3] == b'GIF':                mime = "image/gif"
                return self.process_image(data, mime, question or "Describe this image.")
            # Audio detection by filename
            if hint == "audio" or any(filename.endswith(ext) for ext in [".mp3",".wav",".m4a",".webm",".ogg",".flac"]):
                return self.transcribe_audio(data, filename or "audio.mp3")

        return ProcessedContent(
            content_type=ContentType.TEXT, text=str(data),
            original="text", success=True)
