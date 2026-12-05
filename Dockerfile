# ═══════════════════════════════════════════════════════════════════════════
# Multi-language syntax-check toolchain image
#
# WHY THIS EXISTS: backend/orchestrator.py's _check_syntax() has real,
# working syntax checks for TypeScript (tsc), Go (gofmt), Rust (rustc),
# Java (javac), and C/C++ (gcc/g++) — but they all call shutil.which() first
# and silently skip if the tool isn't installed. Render's default Python
# web service (no Dockerfile) does NOT have any of these installed, so those
# checks have been no-ops. This image installs them so those checks actually
# run.
#
# DEPLOYMENT NOTE: adding this file changes how Render builds your service.
# You need to tell Render to use Docker instead of its native Python
# buildpack — in the Render dashboard, under your service's Settings, set
# "Runtime" to "Docker" (or, if creating the service fresh, choose "Docker"
# instead of "Python 3" when picking the environment). Render will then
# look for this Dockerfile at the repo root automatically.
#
# TRADEOFF: this image is meaningfully larger and slower to build than the
# plain Python buildpack (installing Node/Go/JDK/gcc takes a few extra
# minutes on first deploy, and adds a few hundred MB to the image). Every
# subsequent deploy after that is cached and fast like normal, as long as
# this file itself doesn't change.
# ═══════════════════════════════════════════════════════════════════════════

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# ── System toolchains for syntax checking ───────────────────────────────────
# - nodejs + npm + typescript  → tsc (TypeScript syntax check)
# - golang-go                  → gofmt (Go syntax check)
# - rustc                      → Rust syntax check (Debian's rustc package —
#                                 lighter/faster than a full rustup install;
#                                 sufficient for syntax validation, not for
#                                 building real Rust projects with cargo)
# - default-jdk-headless       → javac (Java syntax check)
# - build-essential            → gcc/g++ (C/C++ syntax check via -fsyntax-only)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gnupg \
    build-essential \
    golang-go \
    rustc \
    default-jdk-headless \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g typescript \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ──────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-bake ChromaDB's default ONNX embedding model (~79MB) into the image so cold
# container requests (/ingest, /chat) never hang downloading it at runtime.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction; DefaultEmbeddingFunction()(['warmup'])"

# ── Application code ─────────────────────────────────────────────────────────
COPY . .

EXPOSE 8000

# Matches your existing render.yaml startCommand exactly
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-keep-alive 75 --timeout-graceful-shutdown 30 --workers 1"]
