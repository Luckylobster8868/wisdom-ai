"""
WISDOM Quantum Router  —  /quantum endpoints
=============================================
Exposes WISDOM's quantum task engine as a REST API.

ENDPOINTS:
  POST /quantum/run             — submit a quantum task
  GET  /quantum/status/{job_id} — poll job status (lightweight)
  GET  /quantum/result/{job_id} — full result including counts + interpretation
  GET  /quantum/backends        — list available QPU backends
  GET  /quantum/jobs            — list recent jobs
  POST /quantum/cancel/{job_id} — cancel a job
  GET  /quantum/tasks           — list all 9 available task types with docs

EXAMPLE — run from any HTTP client or from WISDOM's frontend:

  # Submit a Grover search job
  curl -X POST https://your-app.onrender.com/quantum/run \
    -H "Content-Type: application/json" \
    -d '{"task_type": "grover_search", "params": {"n_qubits": 3, "target": 5}}'

  # Response: {"job_id": "a3f7c2e1...", "status": "QUEUED", ...}

  # Poll status
  curl https://your-app.onrender.com/quantum/status/a3f7c2e1

  # Get result when COMPLETED
  curl https://your-app.onrender.com/quantum/result/a3f7c2e1

CHAT INTEGRATION:
  When user says "run a quantum experiment" or "simulate hydrogen" etc,
  the orchestrator calls run_task() directly and returns the job_id.
  The frontend can poll /quantum/status/{job_id} and display progress.
"""

import os
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from backend.routers.device_control import require_device_control
from pydantic import BaseModel
from typing import Optional
from backend.cognition.quantum_tasks import QuantumTaskEngine, QuantumJob

_PUBLIC_QUANTUM_PATHS = {"/quantum/backends", "/quantum/tasks"}


async def _quantum_owner_gate(
    request: Request,
    x_device_control_secret: str = Header(default="", alias="X-Device-Control-Secret"),
) -> None:
    if request.method == "GET" and request.url.path in _PUBLIC_QUANTUM_PATHS:
        return
    require_device_control(request, x_device_control_secret)


router = APIRouter(
    prefix="/quantum",
    tags=["quantum"],
    dependencies=[Depends(_quantum_owner_gate)],
)

# Singleton engine (initialised once, shared across requests)
_engine: Optional[QuantumTaskEngine] = None

def get_engine() -> QuantumTaskEngine:
    global _engine
    if _engine is None:
        _engine = QuantumTaskEngine()
    return _engine


# ── Request / Response models ────────────────────────────────────────────────

class RunTaskRequest(BaseModel):
    task_type:  str
    params:     dict  = {}
    shots:      int   = 1024
    use_real:   bool  = False     # True = prefer IBM real QPU
    session_id: str   = ""


class JobStatusResponse(BaseModel):
    job_id:       str
    task_type:    str
    status:       str
    backend:      str
    submitted_at: float
    completed_at: Optional[float] = None
    n_qubits:     int   = 0
    shots:        int   = 0
    error:        Optional[str] = None


class JobResultResponse(BaseModel):
    job_id:         str
    task_type:      str
    status:         str
    backend:        str
    counts:         Optional[dict] = None
    interpretation: Optional[str]  = None
    qasm:           Optional[str]  = None
    n_qubits:       int   = 0
    shots:          int   = 0
    latency_s:      float = 0.0
    error:          Optional[str]  = None


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/run")
async def run_task(req: RunTaskRequest) -> dict:
    """
    Submit a quantum task. Returns immediately with job_id.
    Poll /quantum/status/{job_id} to track progress.
    """
    valid_tasks = [
        "bell_state", "grover_search", "qrng",
        "quantum_fourier_transform", "vqe_hydrogen",
        "qaoa_maxcut", "phase_estimation", "superdense_coding", "custom"
    ]
    if req.task_type not in valid_tasks:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_type '{req.task_type}'. "
                   f"Valid options: {valid_tasks}"
        )

    # Custom circuits require QASM string
    if req.task_type == "custom" and not req.params.get("qasm"):
        raise HTTPException(
            status_code=400,
            detail="task_type 'custom' requires params.qasm (OpenQASM 3.0 string)"
        )

    engine = get_engine()
    job    = engine.run_task(
        task_type  = req.task_type,
        params     = req.params,
        shots      = min(max(req.shots, 1), 20000),
        use_real   = req.use_real,
        session_id = req.session_id,
    )

    return {
        "job_id":       job.job_id,
        "status":       job.status,
        "task_type":    job.task_type,
        "backend":      job.backend,
        "submitted_at": job.submitted_at,
        "message":      f"Quantum job queued. Poll /quantum/status/{job.job_id} for updates.",
    }


@router.get("/status/{job_id}")
async def job_status(job_id: str) -> JobStatusResponse:
    """
    Lightweight status check. Returns quickly — safe to poll every second.
    Status values: QUEUED | RUNNING | COMPLETED | FAILED | CANCELLED
    """
    job = get_engine().get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    return JobStatusResponse(
        job_id       = job.job_id,
        task_type    = job.task_type,
        status       = job.status,
        backend      = job.backend,
        submitted_at = job.submitted_at,
        completed_at = job.completed_at,
        n_qubits     = job.n_qubits,
        shots        = job.shots,
        error        = job.error,
    )


@router.get("/result/{job_id}")
async def job_result(job_id: str) -> JobResultResponse:
    """
    Full result including measurement counts and plain-English interpretation.
    Only meaningful when status == COMPLETED.
    """
    job = get_engine().get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    latency = 0.0
    if job.completed_at and job.submitted_at:
        latency = round(job.completed_at - job.submitted_at, 2)

    return JobResultResponse(
        job_id         = job.job_id,
        task_type      = job.task_type,
        status         = job.status,
        backend        = job.backend,
        counts         = job.counts,
        interpretation = job.interpretation,
        qasm           = job.qasm,
        n_qubits       = job.n_qubits,
        shots          = job.shots,
        latency_s      = latency,
        error          = job.error,
    )


@router.get("/backends")
async def list_backends() -> dict:
    """List all available QPU backends (real IBM QPUs + local simulator)."""
    return {"backends": get_engine().list_backends()}


@router.get("/jobs")
async def list_jobs(limit: int = 20) -> dict:
    """List recent quantum jobs (most recent first)."""
    jobs = get_engine().list_jobs(min(limit, 100))
    return {
        "jobs": [
            {
                "job_id":       j.job_id,
                "task_type":    j.task_type,
                "status":       j.status,
                "backend":      j.backend,
                "submitted_at": j.submitted_at,
                "n_qubits":     j.n_qubits,
            }
            for j in jobs
        ]
    }


@router.post("/cancel/{job_id}")
async def cancel_job(job_id: str) -> dict:
    """Cancel a QUEUED or RUNNING job."""
    ok = get_engine().cancel_job(job_id)
    if not ok:
        raise HTTPException(
            status_code=400,
            detail=f"Job '{job_id}' cannot be cancelled (not found or already finished)"
        )
    return {"job_id": job_id, "status": "CANCELLED"}


@router.get("/tasks")
async def list_tasks() -> dict:
    """List all available quantum task types with descriptions and parameters."""
    return {
        "tasks": [
            {
                "type":        "bell_state",
                "name":        "Bell State (Entanglement)",
                "description": "Demonstrates quantum entanglement. Two qubits become "
                               "perfectly correlated regardless of distance.",
                "params":      {},
                "qubits":      2,
                "real_use":    "Quantum cryptography, quantum teleportation, quantum networking",
            },
            {
                "type":        "grover_search",
                "name":        "Grover's Search",
                "description": "Finds a marked item in sqrt(N) steps vs N classical.",
                "params":      {"n_qubits": "int (1-5, default 3)", "target": "int (default 5)"},
                "qubits":      "1-5",
                "real_use":    "Database search, satisfiability problems, cryptanalysis",
            },
            {
                "type":        "qrng",
                "name":        "Quantum Random Number Generator",
                "description": "Generates truly random bits using quantum superposition.",
                "params":      {"n_bits": "int (1-20, default 8)"},
                "qubits":      "1-20",
                "real_use":    "Cryptographic key generation, secure tokens, simulations",
            },
            {
                "type":        "quantum_fourier_transform",
                "name":        "Quantum Fourier Transform",
                "description": "Exponentially faster than classical FFT for quantum states.",
                "params":      {"n_qubits": "int (2-5, default 3)"},
                "qubits":      "2-5",
                "real_use":    "Shor's algorithm (RSA breaking), phase estimation, signal processing",
            },
            {
                "type":        "vqe_hydrogen",
                "name":        "VQE — Hydrogen Molecule",
                "description": "Simulates H2 ground state energy using variational methods.",
                "params":      {},
                "qubits":      2,
                "real_use":    "Drug discovery, materials science, catalyst design",
            },
            {
                "type":        "qaoa_maxcut",
                "name":        "QAOA Max-Cut Optimisation",
                "description": "Quantum optimisation for graph partitioning problems.",
                "params":      {"n_nodes": "int (2-6, default 4)",
                                "edges": "list of [u,v] pairs (optional)"},
                "qubits":      "2-6",
                "real_use":    "Scheduling, portfolio optimisation, ML clustering, logistics",
            },
            {
                "type":        "phase_estimation",
                "name":        "Quantum Phase Estimation",
                "description": "Estimates eigenvalue of a unitary operator.",
                "params":      {"n_counting": "int (2-4, default 3)"},
                "qubits":      "3-5",
                "real_use":    "Shor's algorithm, HHL linear systems, quantum simulation",
            },
            {
                "type":        "superdense_coding",
                "name":        "Superdense Coding",
                "description": "Sends 2 classical bits using 1 qubit via entanglement.",
                "params":      {"bit1": "0 or 1", "bit2": "0 or 1"},
                "qubits":      2,
                "real_use":    "Quantum communication protocols, quantum internet",
            },
            {
                "type":        "custom",
                "name":        "Custom Circuit (OpenQASM 3.0)",
                "description": "Run your own quantum circuit on IBM QPU or Aer.",
                "params":      {"qasm": "OpenQASM 3.0 string (required)"},
                "qubits":      "any",
                "real_use":    "Advanced quantum programming, research experiments",
            },
        ]
    }
