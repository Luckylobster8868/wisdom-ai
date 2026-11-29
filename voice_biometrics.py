"""
Wisdom AI — Voice Biometrics
==============================
Speaker verification so only you, family, and friends can use Wisdom.

How it works:
  Enrollment: say a passphrase 3 times → extract voice embedding → store in memory_db.
  Verification: every "Hey Wisdom" → extract embedding → compare to all profiles.
  If similarity > threshold → authorized, execute command.
  If unknown voice → silently ignore (or log the attempt).

Technology:
  resemblyzer  — lightweight speaker embedding model (50MB, CPU-only)
  Falls back to webrtcvad VAD check if resemblyzer not installed.

Voice roles:
  owner  → full access, all commands
  family → full access
  friend → limited access (no shutdown, lock, sensitive tasks)
  blocked → always rejected

Database: stored in memory_db.voice_profiles via JSON-encoded embeddings.
"""

from __future__ import annotations

import os
import json
import time
import threading
import numpy as np
from typing import Optional
from monitoring.logger import get_logger
from memory_db import _get_conn, _DB_LOCK

logger = get_logger("sentient.biometrics")

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    RESEMBLYZER_OK = True
    _encoder: Optional[VoiceEncoder] = None
    _encoder_lock = threading.Lock()
except ImportError:
    RESEMBLYZER_OK = False
    logger.warning("resemblyzer not installed — voice biometrics disabled. "
                   "pip install resemblyzer")

SIMILARITY_THRESHOLD = 0.82    # cosine similarity required to accept speaker
MIN_AUDIO_SECONDS    = 1.5     # minimum audio length for reliable embedding


# ─────────────────────────────────────────────────────────────────────────────
# Encoder (lazy load)
# ─────────────────────────────────────────────────────────────────────────────

def _get_encoder() -> Optional["VoiceEncoder"]:
    global _encoder
    if not RESEMBLYZER_OK:
        return None
    with _encoder_lock:
        if _encoder is None:
            try:
                _encoder = VoiceEncoder()
                logger.info("VoiceEncoder loaded")
            except Exception as e:
                logger.warning(f"VoiceEncoder load failed: {e}")
                return None
        return _encoder


# ─────────────────────────────────────────────────────────────────────────────
# Embedding extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_embedding(audio_bytes: bytes, sample_rate: int = 16000) -> Optional[np.ndarray]:
    """
    Extract a 256-dimensional speaker embedding from raw audio bytes (WAV).
    Returns None if audio is too short or resemblyzer not available.
    """
    enc = _get_encoder()
    if enc is None:
        return None

    try:
        import io as _io
        import soundfile as _sf

        # Load WAV bytes
        data, sr = _sf.read(_io.BytesIO(audio_bytes), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)   # stereo → mono

        # Check minimum length
        duration = len(data) / sr
        if duration < MIN_AUDIO_SECONDS:
            logger.debug(f"Audio too short for embedding: {duration:.1f}s < {MIN_AUDIO_SECONDS}s")
            return None

        # Resample to 16kHz if needed
        if sr != 16000:
            import librosa
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)

        wav = preprocess_wav(data, source_sr=16000)
        embedding = enc.embed_utterance(wav)
        return embedding

    except Exception as e:
        logger.warning(f"Embedding extraction failed: {e}")
        return None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors — 1.0 = identical."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ─────────────────────────────────────────────────────────────────────────────
# Profile management
# ─────────────────────────────────────────────────────────────────────────────

def enroll(
    name:        str,
    audio_clips: list[bytes],    # 3+ clips of the person speaking
    role:        str = "family", # 'owner' | 'family' | 'friend' | 'blocked'
    sample_rate: int = 16000,
) -> bool:
    """
    Enroll a speaker by averaging embeddings from 3+ audio clips.
    More clips = more reliable verification.

    Usage:
        Record 3 short clips (3-5 seconds each) of the person speaking naturally.
        Call enroll("Mukesh", [clip1, clip2, clip3], role="owner")
    """
    if not RESEMBLYZER_OK:
        logger.warning("Cannot enroll — resemblyzer not installed")
        return False

    if len(audio_clips) < 2:
        logger.warning("Need at least 2 audio clips for reliable enrollment")
        return False

    embeddings = []
    for i, clip in enumerate(audio_clips):
        emb = extract_embedding(clip, sample_rate)
        if emb is not None:
            embeddings.append(emb)
            logger.debug(f"Clip {i+1}/{len(audio_clips)} embedded successfully")

    if not embeddings:
        logger.warning(f"No valid embeddings from {len(audio_clips)} clips")
        return False

    # Average embedding — more stable than any single clip
    avg_embedding = np.mean(embeddings, axis=0)

    # Store in DB
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """INSERT INTO voice_profiles (name, embedding, role)
                   VALUES (?,?,?)
                   ON CONFLICT(name) DO UPDATE SET
                     embedding=excluded.embedding,
                     role=excluded.role""",
                (name, json.dumps(avg_embedding.tolist()), role)
            )
            conn.commit()
            logger.info(f"Enrolled '{name}' as {role} from {len(embeddings)} clips")
            return True
        finally:
            conn.close()


def get_all_profiles() -> list[dict]:
    """Load all enrolled voice profiles from DB."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute(
                "SELECT name, embedding, role, total_commands FROM voice_profiles"
            ).fetchall()
            profiles = []
            for r in rows:
                try:
                    emb = np.array(json.loads(r["embedding"]), dtype=np.float32)
                    profiles.append({
                        "name":           r["name"],
                        "embedding":      emb,
                        "role":           r["role"],
                        "total_commands": r["total_commands"],
                    })
                except Exception:
                    pass
            return profiles
        finally:
            conn.close()


def update_last_seen(name: str) -> None:
    """Update last_seen and increment command count for a profile."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """UPDATE voice_profiles SET
                   last_seen=?, total_commands=total_commands+1
                   WHERE name=?""",
                (time.time(), name)
            )
            conn.commit()
        finally:
            conn.close()


def delete_profile(name: str) -> bool:
    """Remove a voice profile."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute(
                "DELETE FROM voice_profiles WHERE name=?", (name,)
            ).rowcount
            conn.commit()
            return rows > 0
        finally:
            conn.close()


def list_profiles() -> list[dict]:
    """List enrolled profiles without embeddings (for display)."""
    with _DB_LOCK:
        conn = _get_conn()
        try:
            rows = conn.execute(
                """SELECT name, role, total_commands,
                          datetime(enrolled, 'unixepoch') as enrolled_at,
                          datetime(last_seen, 'unixepoch') as last_seen_at
                   FROM voice_profiles ORDER BY enrolled"""
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────

class VerificationResult:
    """Result of a speaker verification attempt."""
    def __init__(
        self,
        authorized:  bool,
        name:        Optional[str] = None,
        role:        Optional[str] = None,
        similarity:  float = 0.0,
        reason:      str = "",
    ):
        self.authorized = authorized
        self.name       = name
        self.role       = role
        self.similarity = similarity
        self.reason     = reason

    def __repr__(self):
        if self.authorized:
            return f"VerificationResult(authorized=True, name={self.name!r}, similarity={self.similarity:.3f})"
        return f"VerificationResult(authorized=False, reason={self.reason!r})"


def verify(
    audio_bytes:  bytes,
    sample_rate:  int = 16000,
    require_role: Optional[str] = None,   # None=any authorized, 'owner'=owner only
) -> VerificationResult:
    """
    Verify the speaker from audio bytes.

    If resemblyzer is unavailable or no profiles are enrolled → deny access.
    Voice biometrics must never grant access when verification is unavailable.
    If speaker matches a profile → returns their name and role.
    If speaker is blocked → returns authorized=False.
    If speaker is unknown → returns authorized=False.

    Args:
        audio_bytes:  Raw WAV bytes of the spoken audio
        sample_rate:  Sample rate (default 16000)
        require_role: If set, only this role is accepted ('owner', 'family', etc.)

    Returns:
        VerificationResult
    """
    # Authentication must fail closed when the verifier or enrollment data
    # is unavailable. A missing optional dependency is not proof of identity.
    if not RESEMBLYZER_OK:
        logger.warning("Voice verification denied: resemblyzer is not installed")
        return VerificationResult(
            False,
            reason="voice verification unavailable — install resemblyzer and enroll an authorized profile",
        )

    try:
        profiles = get_all_profiles()
    except Exception as exc:
        logger.error(f"Voice profile lookup failed: {exc}")
        return VerificationResult(False, reason="voice profile lookup failed")

    if not profiles:
        logger.warning("Voice verification denied: no voice profiles are enrolled")
        return VerificationResult(
            False,
            reason="no voice profiles enrolled — enroll an authorized speaker before using voice authentication",
        )

    # Extract embedding from incoming audio
    embedding = extract_embedding(audio_bytes, sample_rate)
    if embedding is None:
        return VerificationResult(
            False,
            reason="audio too short or could not extract embedding"
        )

    # Compare against all profiles
    best_similarity = 0.0
    best_profile    = None

    for profile in profiles:
        sim = cosine_similarity(embedding, profile["embedding"])
        logger.debug(f"Similarity to {profile['name']}: {sim:.3f}")
        if sim > best_similarity:
            best_similarity = sim
            best_profile    = profile

    if best_profile is None:
        return VerificationResult(False, reason="no profiles to compare against")

    # Check threshold
    if best_similarity < SIMILARITY_THRESHOLD:
        logger.info(f"Unknown speaker (best match: {best_profile['name']} at {best_similarity:.3f})")
        return VerificationResult(
            False,
            similarity=best_similarity,
            reason=f"unknown speaker — closest match {best_profile['name']} at {best_similarity:.1%}",
        )

    name = best_profile["name"]
    role = best_profile["role"]

    # Blocked profiles
    if role == "blocked":
        logger.warning(f"Blocked profile attempted access: {name}")
        return VerificationResult(
            False,
            name=name,
            role=role,
            similarity=best_similarity,
            reason=f"{name} is blocked",
        )

    # Role check
    if require_role and role != require_role:
        return VerificationResult(
            False,
            name=name,
            role=role,
            similarity=best_similarity,
            reason=f"{name} has role '{role}' but '{require_role}' required",
        )

    # Authorized
    update_last_seen(name)
    logger.info(f"Verified: {name} ({role}) — similarity {best_similarity:.3f}")
    return VerificationResult(
        True,
        name=name,
        role=role,
        similarity=best_similarity,
        reason="verified",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Role-based permission check
# ─────────────────────────────────────────────────────────────────────────────

# Actions that only the owner can perform
_OWNER_ONLY = {
    "shutdown", "restart", "lock_screen", "sleep",
    "delete_profile", "enroll", "set_blocked",
}

# Actions that friends cannot perform (family + owner only)
_FAMILY_ONLY = {
    "open_private_app", "read_file", "access_camera",
}


def is_action_allowed(action: str, role: Optional[str]) -> bool:
    """
    Check if a role is allowed to perform a given action.
    Called after verification to enforce role-based access.
    """
    if role is None:
        return False   # unverified
    if role == "owner":
        return True    # owner can do everything
    if role == "blocked":
        return False
    if action in _OWNER_ONLY:
        return role == "owner"
    if action in _FAMILY_ONLY:
        return role in ("owner", "family")
    return True        # everything else is allowed for family and friends


# ─────────────────────────────────────────────────────────────────────────────
# Enrollment helper — interactive CLI
# ─────────────────────────────────────────────────────────────────────────────

def interactive_enroll(name: str, role: str = "family", n_clips: int = 3) -> bool:
    """
    Record n_clips from the microphone and enroll the speaker.
    Call this from command line or agent: enroll_voice("Mukesh", role="owner")
    """
    try:
        import sounddevice as _sd
        import scipy.io.wavfile as _wav
        import io as _io
        import numpy as _np

        SR       = 16000
        DURATION = 5      # seconds per clip
        clips    = []

        print(f"\nEnrolling '{name}' as {role}")
        print(f"Will record {n_clips} clips of {DURATION} seconds each.")
        print("Speak naturally — say anything for each clip.\n")

        for i in range(n_clips):
            input(f"Press ENTER when ready for clip {i+1}/{n_clips}...")
            print(f"Recording clip {i+1}... speak now!")
            audio = _sd.rec(int(DURATION * SR), samplerate=SR,
                             channels=1, dtype="float32")
            _sd.wait()
            print(f"Clip {i+1} recorded.")

            audio_i16 = (_np.clip(audio, -1, 1) * 32767).astype(_np.int16)
            buf = _io.BytesIO()
            _wav.write(buf, SR, audio_i16)
            clips.append(buf.getvalue())

        success = enroll(name, clips, role=role, sample_rate=SR)
        if success:
            print(f"\n✓ '{name}' enrolled successfully as {role}.")
        else:
            print(f"\n✗ Enrollment failed — check logs.")
        return success

    except ImportError as e:
        logger.error(f"Missing package for enrollment: {e} — pip install sounddevice scipy")
        return False
    except Exception as e:
        logger.error(f"Interactive enrollment failed: {e}")
        return False
