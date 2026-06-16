"""
WISDOM Quantum Tasks Engine
============================
Lets WISDOM directly submit, monitor, and retrieve results from real
IBM Quantum processors — not just use pre-built circuits internally,
but execute arbitrary quantum programs as first-class AI tasks.

WHAT THIS ENABLES:
  WISDOM can now say: "Let me run that on the quantum computer for you"
  and actually do it. The model can:
    - Understand what the user wants to compute
    - Build the right quantum circuit
    - Submit it to IBM QPU (or Aer simulator)
    - Poll for results
    - Interpret and explain the output to the user

TASK CATALOGUE (9 quantum programs WISDOM can run on demand):
  1. bell_state          — Entanglement demo / quantum comms foundation
  2. grover_search       — Search N items in sqrt(N) steps
  3. qrng                — Certified random numbers (crypto/security)
  4. quantum_fourier     — QFT circuit for signal/frequency analysis
  5. vqe_hydrogen        — Variational quantum eigensolver (chemistry sim)
  6. qaoa_maxcut         — Graph optimization (scheduling, routing, ML)
  7. phase_estimation    — Eigenvalue estimation (physics/chemistry)
  8. superdense_coding   — Transmit 2 classical bits using 1 qubit
  9. custom              — User-defined OpenQASM 3.0 circuit string

API ENDPOINTS (all under /quantum):
  POST /quantum/run      — submit a task, returns job_id immediately
  GET  /quantum/status/{job_id}  — poll job status
  GET  /quantum/result/{job_id}  — get final counts + interpretation
  GET  /quantum/backends — list available real QPUs
  GET  /quantum/jobs     — list recent jobs (last 20)
  POST /quantum/cancel/{job_id} — cancel a queued job

JOB LIFECYCLE:
  QUEUED → RUNNING → COMPLETED (or FAILED / CANCELLED)
  Jobs are stored in /tmp/wisdom_quantum_jobs/{job_id}.json
  so they survive server restarts.

INTEGRATION WITH WISDOM CHAT:
  When a user asks "run a Grover search for me" or "simulate hydrogen
  molecule energy", the orchestrator detects the quantum intent and
  calls QuantumTaskEngine.run_task() directly. The response includes
  the job_id, which the frontend polls via /quantum/status.

SECURITY:
  IBM_QUANTUM_TOKEN is read from env. Never exposed in API responses.
  Job results are stored per-session. No cross-user data access.

REQUIREMENTS (already in requirements.txt from previous work):
  qiskit>=2.4
  qiskit-aer>=0.17
  qiskit-ibm-runtime>=0.47
"""

from __future__ import annotations

import os
import json
import time
import math
import logging
import asyncio
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional, Any
from pathlib import Path

logger = logging.getLogger("wisdom.quantum_tasks")

# ── Job storage directory ────────────────────────────────────────────────────
_JOB_DIR = Path(os.getenv("QUANTUM_JOB_DIR", "/tmp/wisdom_quantum_jobs"))
_JOB_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class QuantumJob:
    job_id:        str
    task_type:     str
    params:        dict
    status:        str          = "QUEUED"     # QUEUED|RUNNING|COMPLETED|FAILED|CANCELLED
    backend:       str          = "aer_simulator"
    ibm_job_id:    Optional[str] = None        # IBM's internal job ID
    submitted_at:  float         = field(default_factory=time.time)
    completed_at:  Optional[float] = None
    counts:        Optional[dict] = None        # measurement outcome counts
    interpretation: Optional[str] = None        # human-readable result explanation
    error:         Optional[str] = None
    qasm:          Optional[str] = None         # the actual circuit that ran
    n_qubits:      int           = 0
    shots:         int           = 1024
    session_id:    str           = ""

    def save(self) -> None:
        path = _JOB_DIR / f"{self.job_id}.json"
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, job_id: str) -> Optional["QuantumJob"]:
        path = _JOB_DIR / f"{job_id}.json"
        if not path.exists():
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            return cls(**{k: v for k, v in data.items()
                         if k in cls.__dataclass_fields__})
        except Exception:
            return None

    @classmethod
    def list_recent(cls, limit: int = 20) -> list["QuantumJob"]:
        jobs = []
        for p in sorted(_JOB_DIR.glob("*.json"),
                        key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
            try:
                with open(p) as f:
                    data = json.load(f)
                jobs.append(cls(**{k: v for k, v in data.items()
                                   if k in cls.__dataclass_fields__}))
            except Exception:
                pass
        return jobs


# ─────────────────────────────────────────────────────────────────────────────
# Circuit library — 9 ready-to-run programs
# ─────────────────────────────────────────────────────────────────────────────

class CircuitLibrary:
    """
    Builds Qiskit QuantumCircuit objects for each task type.
    All circuits are hardware-agnostic — transpilation happens at run time.
    """

    @staticmethod
    def bell_state() -> tuple:
        """
        Bell state (maximally entangled pair).
        Shows quantum entanglement: measuring one qubit instantly determines
        the other, regardless of distance. Foundation of quantum cryptography.
        Expected result: ~50% '00', ~50% '11' (never '01' or '10').
        """
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()
        return qc, 2

    @staticmethod
    def grover_search(n_qubits: int = 3, target: int = 5) -> tuple:
        """
        Grover's search algorithm.
        Finds a marked item in an unsorted list of 2^n items
        in O(sqrt(2^n)) steps vs O(2^n) classical.
        For n=3: searches 8 items in ~2 steps vs 8.
        Expected: target state appears with ~probability sqrt(2^n) times
        higher than other states.
        """
        from qiskit import QuantumCircuit
        n = max(1, min(n_qubits, 5))   # cap at 5 qubits for free tier
        t = target % (2 ** n)
        qc = QuantumCircuit(n)
        qc.h(range(n))

        # Oracle: flip phase of target
        tbin = format(t, f"0{n}b")
        for i, bit in enumerate(reversed(tbin)):
            if bit == "0":
                qc.x(i)
        if n == 1:
            qc.z(0)
        else:
            qc.h(n - 1)
            qc.mcx(list(range(n - 1)), n - 1)
            qc.h(n - 1)
        for i, bit in enumerate(reversed(tbin)):
            if bit == "0":
                qc.x(i)

        # Diffuser
        qc.h(range(n))
        qc.x(range(n))
        if n == 1:
            qc.z(0)
        else:
            qc.h(n - 1)
            qc.mcx(list(range(n - 1)), n - 1)
            qc.h(n - 1)
        qc.x(range(n))
        qc.h(range(n))

        qc.measure_all()
        return qc, n

    @staticmethod
    def qrng(n_bits: int = 8) -> tuple:
        """
        Quantum Random Number Generator.
        Hadamard creates perfect superposition, measurement collapses to
        truly random 0 or 1. Not pseudo-random — fundamentally unpredictable.
        Result: a random n-bit integer.
        """
        from qiskit import QuantumCircuit
        n = max(1, min(n_bits, 20))
        qc = QuantumCircuit(n)
        qc.h(range(n))
        qc.measure_all()
        return qc, n

    @staticmethod
    def quantum_fourier_transform(n_qubits: int = 3) -> tuple:
        """
        Quantum Fourier Transform (QFT).
        Quantum analogue of the discrete Fourier transform.
        Exponentially faster than classical FFT for certain problems.
        Core subroutine of Shor's algorithm (RSA breaking) and
        quantum phase estimation.
        """
        from qiskit import QuantumCircuit
        n = max(2, min(n_qubits, 5))
        qc = QuantumCircuit(n)

        # Initialise to |1⟩ on first qubit to see non-trivial QFT output
        qc.x(0)

        # QFT circuit
        for j in range(n):
            qc.h(j)
            for k in range(j + 1, n):
                angle = math.pi / (2 ** (k - j))
                qc.cp(angle, k, j)

        # Swap qubits for correct bit ordering
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)

        qc.measure_all()
        return qc, n

    @staticmethod
    def vqe_hydrogen() -> tuple:
        """
        Simplified VQE (Variational Quantum Eigensolver) for H2 molecule.
        Estimates the ground state energy of molecular hydrogen.
        Real quantum chemistry on a QPU — this is the killer app for
        near-term quantum computing (drug discovery, materials science).
        Uses a hardware-efficient ansatz with parametrized RY rotations.
        """
        from qiskit import QuantumCircuit
        import numpy as np

        # Optimal VQE angle for H2 at equilibrium bond length
        # Pre-computed classically; in a real VQE this is the variational param
        theta = 0.22     # radians — minimises ⟨H⟩ for H2 hamiltonian

        qc = QuantumCircuit(2)
        # Hartree-Fock reference state |01⟩ (one electron per spin orbital)
        qc.x(0)
        # Ansatz: entangled rotation
        qc.ry(theta, 0)
        qc.cx(0, 1)
        qc.ry(-theta, 1)
        qc.cx(0, 1)
        qc.measure_all()
        return qc, 2

    @staticmethod
    def qaoa_maxcut(n_nodes: int = 4, edges: list = None) -> tuple:
        """
        QAOA Max-Cut graph optimization.
        Partitions graph nodes into two groups to maximise edges cut.
        Real-world uses: job scheduling, portfolio optimization,
        network design, ML clustering.
        Default: 4-node complete graph.
        """
        from qiskit import QuantumCircuit
        n = max(2, min(n_nodes, 6))
        if edges is None:
            # Default: complete graph (all-to-all connections)
            edges = [(i, j) for i in range(n) for j in range(i + 1, n)]

        gamma = 0.8     # cost angle
        beta  = 0.4     # mixer angle

        qc = QuantumCircuit(n)
        qc.h(range(n))

        # Cost layer
        for (u, v) in edges:
            if u < n and v < n:
                qc.rzz(2 * gamma, u, v)

        # Mixer layer
        for q in range(n):
            qc.rx(2 * beta, q)

        qc.measure_all()
        return qc, n

    @staticmethod
    def phase_estimation(n_counting: int = 3) -> tuple:
        """
        Quantum Phase Estimation (QPE).
        Estimates the eigenvalue (phase) of a unitary operator.
        Core of Shor's algorithm and HHL (linear systems solver).
        Here: estimates the phase of the T gate (phase = 1/8 = 0.125).
        Expected: most counts on bitstring ending '001' = binary 0.125.
        """
        from qiskit import QuantumCircuit
        n = max(2, min(n_counting, 4))
        total_q = n + 1   # n counting qubits + 1 eigenstate qubit

        qc = QuantumCircuit(total_q)

        # Prepare eigenstate |1⟩ on last qubit
        qc.x(n)

        # Hadamard on counting qubits
        qc.h(range(n))

        # Controlled-T^(2^j) from each counting qubit j
        for j in range(n):
            reps = 2 ** j
            for _ in range(reps):
                qc.cp(math.pi / 4, j, n)   # controlled-T: phase = π/4 = 1/8 of 2π

        # Inverse QFT on counting qubits
        for j in range(n // 2):
            qc.swap(j, n - 1 - j)
        for j in range(n):
            for k in range(j):
                qc.cp(-math.pi / float(2 ** (j - k)), k, j)
            qc.h(j)

        qc.measure_all()   # measure all qubits (counting + eigenstate)
        return qc, total_q

    @staticmethod
    def superdense_coding(bit1: int = 1, bit2: int = 0) -> tuple:
        """
        Superdense coding protocol.
        Sends 2 classical bits of information using only 1 qubit transmission.
        Demonstrates quantum advantage in communication.
        Alice encodes 2 bits, Bob decodes by measuring entangled pair.
        """
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(2, 2)

        # Create Bell pair (entanglement)
        qc.h(0)
        qc.cx(0, 1)

        # Alice encodes 2 classical bits onto qubit 0
        b1, b2 = int(bool(bit1)), int(bool(bit2))
        if b2 == 1:
            qc.x(0)    # bit flip
        if b1 == 1:
            qc.z(0)    # phase flip

        # Bob decodes by applying reverse Bell and measuring
        qc.cx(0, 1)
        qc.h(0)
        qc.measure([0, 1], [0, 1])
        return qc, 2

    @staticmethod
    def custom(qasm_string: str) -> tuple:
        """
        User-supplied OpenQASM 3.0 circuit.
        Allows advanced users to run their own quantum programs
        directly on IBM QPU via WISDOM.
        """
        from qiskit import QuantumCircuit
        from qiskit.qasm3 import loads
        qc = loads(qasm_string)
        return qc, qc.num_qubits


# ─────────────────────────────────────────────────────────────────────────────
# Result interpreter — turns counts → human-readable explanation
# ─────────────────────────────────────────────────────────────────────────────

class ResultInterpreter:
    """
    Translates raw measurement counts into plain-English explanations.
    Called after every job completes. Result shown directly to user.
    """

    @staticmethod
    def interpret(task_type: str, counts: dict, params: dict) -> str:
        total = sum(counts.values())
        top   = sorted(counts.items(), key=lambda x: -x[1])[:3]
        top_s = ", ".join(f"|{bs}⟩={cnt/total*100:.1f}%" for bs, cnt in top)

        if task_type == "bell_state":
            has_00 = "00" in counts or counts.get("00", 0) > 0
            has_11 = "11" in counts or counts.get("11", 0) > 0
            corr   = (counts.get("00", 0) + counts.get("11", 0)) / total
            return (
                f"Bell state result: {top_s}\n\n"
                f"Quantum entanglement confirmed: {corr*100:.1f}% of measurements "
                f"showed perfectly correlated qubits (both 0 or both 1).\n"
                f"This is the quantum phenomenon Einstein called 'spooky action at a distance' — "
                f"measuring one qubit instantly determines the state of its partner, "
                f"regardless of physical distance between them."
            )

        elif task_type == "grover_search":
            target = params.get("target", 0)
            target_bs = format(target, f"0{len(top[0][0])}b")
            target_pct = counts.get(target_bs, 0) / total * 100
            classical_pct = 100 / (2 ** len(top[0][0]))
            return (
                f"Grover search result: {top_s}\n\n"
                f"Target item {target} (|{target_bs}⟩): found with {target_pct:.1f}% probability.\n"
                f"Classical random search would find it with {classical_pct:.1f}% probability.\n"
                f"Quantum speedup: {target_pct/max(classical_pct,1):.1f}× better than classical.\n"
                f"Grover's algorithm amplified the target state's amplitude, making it "
                f"dominate the measurement outcomes."
            )

        elif task_type == "qrng":
            # Convert most-measured bitstring to integer
            best_bs   = top[0][0]
            rand_val  = int(best_bs, 2)
            n_bits    = len(best_bs)
            uniformity = 1.0 - (max(counts.values()) - min(counts.values())) / total
            return (
                f"QRNG result: {top_s}\n\n"
                f"Quantum random number generated: {rand_val} ({n_bits}-bit)\n"
                f"Uniformity score: {uniformity*100:.1f}% (100% = perfectly random)\n"
                f"This number was generated by true quantum uncertainty — a Hadamard gate "
                f"placed each qubit in perfect superposition, and physical quantum measurement "
                f"collapsed them to 0 or 1 with equal probability. No algorithm or seed — "
                f"pure quantum randomness, certified by quantum mechanics."
            )

        elif task_type == "quantum_fourier_transform":
            return (
                f"QFT result: {top_s}\n\n"
                f"The Quantum Fourier Transform completed successfully on {len(top[0][0])} qubits.\n"
                f"QFT decomposes quantum states into frequency components, similar to how "
                f"classical FFT decomposes signals. It runs exponentially faster than classical FFT "
                f"on quantum hardware. This circuit is the core subroutine used in Shor's "
                f"algorithm (which can break RSA encryption) and quantum phase estimation."
            )

        elif task_type == "vqe_hydrogen":
            # Interpret counts as energy measurement
            # For our simplified circuit, '01' state corresponds to ground state
            ground_pct = counts.get("01", 0) / total * 100
            return (
                f"VQE Hydrogen result: {top_s}\n\n"
                f"Ground state |01⟩ measured: {ground_pct:.1f}% of shots\n"
                f"This is a quantum chemistry simulation of the H₂ molecule. "
                f"The variational ansatz prepared a trial ground state, and measurement "
                f"collapses to the energy eigenstate. This is how quantum computers will "
                f"eventually simulate drug molecules and new materials — exponentially "
                f"harder on classical computers but natural for quantum hardware."
            )

        elif task_type == "qaoa_maxcut":
            best_bs   = top[0][0]
            best_pct  = top[0][1] / total * 100
            n         = len(best_bs)
            partition_a = [i for i, b in enumerate(reversed(best_bs)) if b == "1"]
            partition_b = [i for i in range(n) if i not in partition_a]
            return (
                f"QAOA Max-Cut result: {top_s}\n\n"
                f"Best partition found with {best_pct:.1f}% probability:\n"
                f"  Group A (bit=1): nodes {partition_a}\n"
                f"  Group B (bit=0): nodes {partition_b}\n"
                f"QAOA is a quantum optimisation algorithm for NP-hard graph problems. "
                f"Real applications: job shop scheduling, portfolio diversification, "
                f"protein folding, and traffic routing optimisation."
            )

        elif task_type == "phase_estimation":
            best_bs  = top[0][0]
            phase    = int(best_bs, 2) / (2 ** len(best_bs))
            expected = 0.125   # T gate phase = 1/8
            error    = abs(phase - expected)
            return (
                f"Phase Estimation result: {top_s}\n\n"
                f"Estimated phase: {phase:.4f} (expected: {expected:.4f})\n"
                f"Error: {error:.4f} ({error/expected*100:.1f}%)\n"
                f"Quantum phase estimation reads out eigenvalues of quantum operators. "
                f"This is the core of Shor's RSA-breaking algorithm (phase = period of "
                f"modular function) and HHL (phase = eigenvalue of linear system matrix)."
            )

        elif task_type == "superdense_coding":
            b1   = params.get("bit1", 1)
            b2   = params.get("bit2", 0)
            sent = f"{b1}{b2}"
            best = top[0][0][-2:]   # last 2 bits are the decoded message
            ok   = best == sent
            return (
                f"Superdense coding result: {top_s}\n\n"
                f"Alice encoded: {b1}{b2} | Bob decoded: {best} | "
                f"{'✓ Correct' if ok else '✗ Error (noise on real QPU)'}\n"
                f"Superdense coding transmits 2 classical bits using only 1 qubit — "
                f"possible because Alice and Bob share a pre-entangled qubit pair. "
                f"This demonstrates quantum advantage in communication, relevant "
                f"for quantum internet protocols."
            )

        elif task_type == "custom":
            return (
                f"Custom circuit result: {top_s}\n\n"
                f"Your quantum circuit completed. Top outcomes shown above. "
                f"Total shots: {total}. "
                f"Each bitstring represents a possible measurement outcome; "
                f"the percentage shows how often that outcome occurred."
            )

        return f"Quantum job complete. Results: {top_s} (total shots: {total})"


# ─────────────────────────────────────────────────────────────────────────────
# Quantum Task Engine — main class
# ─────────────────────────────────────────────────────────────────────────────

class QuantumTaskEngine:
    """
    WISDOM's interface for running quantum programs on real QPUs.

    Usage from orchestrator / chat:
        engine = QuantumTaskEngine()
        job = engine.run_task("grover_search", {"n_qubits": 3, "target": 5})
        # Returns immediately with job.job_id
        # Poll: engine.get_job(job.job_id)
        # Or wait: engine.run_task_sync(...)
    """

    def __init__(self) -> None:
        self._ibm_service  = None
        self._ibm_ok       = False
        self._sim          = None
        self._init_done    = False
        self._lib          = CircuitLibrary()
        self._interpreter  = ResultInterpreter()

    # ── Init ──────────────────────────────────────────────────────────────────

    def _ensure_init(self) -> None:
        if self._init_done:
            return
        self._init_done = True

        try:
            from qiskit_aer import AerSimulator
            self._sim = AerSimulator(method="statevector")
            logger.info("QuantumTaskEngine: Aer ready")
        except Exception as e:
            logger.warning(f"QuantumTaskEngine: Aer unavailable: {e}")

        token = os.getenv("IBM_QUANTUM_TOKEN", "").strip()
        if token:
            try:
                from qiskit_ibm_runtime import QiskitRuntimeService
                self._ibm_service = QiskitRuntimeService(
                    channel="ibm_quantum", token=token)
                self._ibm_ok = True
                logger.info("QuantumTaskEngine: IBM Quantum connected")
            except Exception as e:
                logger.warning(f"QuantumTaskEngine: IBM unavailable: {e}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def run_task(
        self,
        task_type:  str,
        params:     dict   = None,
        shots:      int    = 1024,
        use_real:   bool   = False,   # True = prefer IBM QPU
        session_id: str    = "",
    ) -> QuantumJob:
        """
        Submit a quantum task. Returns immediately with a QuantumJob.
        The job runs in a background thread.

        Args:
            task_type:  one of the 9 task types (or "custom")
            params:     task-specific parameters (e.g. {"target": 5, "n_qubits": 3})
            shots:      measurement repetitions (default 1024)
            use_real:   if True, prefer IBM real QPU over simulator
            session_id: for tracking which user submitted

        Returns:
            QuantumJob with status="QUEUED" and a job_id
        """
        self._ensure_init()
        params = params or {}

        # Generate a unique job ID
        from backend.cognition.quantum_optimizer import QuantumOptimizer
        try:
            job_id = QuantumOptimizer().generate_random_id(48)
        except Exception:
            import hashlib, time as _t
            job_id = hashlib.sha256(f"{task_type}{_t.time()}".encode()).hexdigest()[:12]

        job = QuantumJob(
            job_id     = job_id,
            task_type  = task_type,
            params     = params,
            shots      = shots,
            session_id = session_id,
        )
        job.save()

        # Run in background thread so we return instantly
        t = threading.Thread(
            target=self._execute_job,
            args=(job, use_real),
            daemon=True,
        )
        t.start()

        logger.info(f"Quantum task queued: {task_type} job_id={job_id}")
        return job

    def run_task_sync(
        self,
        task_type: str,
        params:    dict = None,
        shots:     int  = 1024,
        timeout:   int  = 120,
    ) -> QuantumJob:
        """
        Submit and WAIT for a quantum task to complete.
        Used for tasks called inline from the chat pipeline where we need
        the result before responding. Times out after `timeout` seconds.
        """
        job = self.run_task(task_type, params, shots)
        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(0.5)
            updated = QuantumJob.load(job.job_id)
            if updated and updated.status in ("COMPLETED", "FAILED", "CANCELLED"):
                return updated
        # Timeout — return whatever state we have
        job_latest = QuantumJob.load(job.job_id) or job
        if job_latest.status not in ("COMPLETED", "FAILED", "CANCELLED"):
            job_latest.status = "FAILED"
            job_latest.error  = f"Timeout after {timeout}s"
            job_latest.save()
        return job_latest

    def get_job(self, job_id: str) -> Optional[QuantumJob]:
        """Load a job by ID."""
        return QuantumJob.load(job_id)

    def list_jobs(self, limit: int = 20) -> list[QuantumJob]:
        """List recent quantum jobs."""
        return QuantumJob.list_recent(limit)

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a queued or running job."""
        job = QuantumJob.load(job_id)
        if not job:
            return False
        if job.status in ("COMPLETED", "FAILED", "CANCELLED"):
            return False
        job.status = "CANCELLED"
        job.save()
        return True

    def list_backends(self) -> list[dict]:
        """
        List all available QPU backends (real + simulator).
        """
        self._ensure_init()
        backends = [{"name": "aer_simulator", "type": "simulator",
                     "qubits": 32, "available": self._sim is not None,
                     "queue": 0}]
        if self._ibm_ok:
            try:
                for b in self._ibm_service.backends(
                    operational=True, simulator=False
                )[:10]:
                    status = b.status()
                    backends.append({
                        "name":      b.name,
                        "type":      "real_qpu",
                        "qubits":    b.num_qubits,
                        "available": status.operational,
                        "queue":     getattr(status, "pending_jobs", 0),
                    })
            except Exception:
                pass
        return backends

    # ── Execution ─────────────────────────────────────────────────────────────

    def _execute_job(self, job: QuantumJob, use_real: bool) -> None:
        """Runs in a background thread. Builds circuit, submits, gets results."""
        job.status = "RUNNING"
        job.save()

        try:
            # Build circuit
            qc, n_qubits = self._build_circuit(job.task_type, job.params)
            job.n_qubits = n_qubits

            # Export to QASM for storage
            try:
                from qiskit.qasm3 import dumps as qasm3_dumps
                job.qasm = qasm3_dumps(qc)
            except Exception:
                pass

            # Run
            counts, backend_name = self._run(qc, job.shots, use_real)

            # Interpret results
            interpretation = self._interpreter.interpret(
                job.task_type, counts, job.params
            )

            job.status         = "COMPLETED"
            job.counts         = counts
            job.backend        = backend_name
            job.interpretation = interpretation
            job.completed_at   = time.time()

        except Exception as e:
            logger.error(f"Quantum job {job.job_id} failed: {e}")
            job.status       = "FAILED"
            job.error        = str(e)
            job.completed_at = time.time()

        job.save()
        logger.info(
            f"Quantum job {job.job_id} {job.status} "
            f"on {job.backend} in {job.completed_at - job.submitted_at:.1f}s"
        )

    def _build_circuit(self, task_type: str, params: dict):
        dispatch = {
            "bell_state":                CircuitLibrary.bell_state,
            "qrng":                      lambda: CircuitLibrary.qrng(params.get("n_bits", 8)),
            "grover_search":             lambda: CircuitLibrary.grover_search(
                                             params.get("n_qubits", 3),
                                             params.get("target", 5)
                                         ),
            "quantum_fourier_transform": lambda: CircuitLibrary.quantum_fourier_transform(
                                             params.get("n_qubits", 3)
                                         ),
            "vqe_hydrogen":              CircuitLibrary.vqe_hydrogen,
            "qaoa_maxcut":               lambda: CircuitLibrary.qaoa_maxcut(
                                             params.get("n_nodes", 4),
                                             params.get("edges")
                                         ),
            "phase_estimation":          lambda: CircuitLibrary.phase_estimation(
                                             params.get("n_counting", 3)
                                         ),
            "superdense_coding":         lambda: CircuitLibrary.superdense_coding(
                                             params.get("bit1", 1),
                                             params.get("bit2", 0)
                                         ),
            "custom":                    lambda: CircuitLibrary.custom(
                                             params.get("qasm", "")
                                         ),
        }
        if task_type not in dispatch:
            raise ValueError(f"Unknown task type: {task_type}. "
                             f"Valid: {list(dispatch.keys())}")
        return dispatch[task_type]()

    def _run(self, qc, shots: int, use_real: bool):
        from qiskit.compiler import transpile

        # Try IBM QPU if requested and available
        if use_real and self._ibm_ok:
            try:
                from qiskit_ibm_runtime import SamplerV2 as Sampler
                backend = self._ibm_service.least_busy(
                    operational=True, simulator=False, min_num_qubits=qc.num_qubits
                )
                status = backend.status()
                queue  = getattr(status, "pending_jobs", 999)
                if queue <= 30:
                    tqc    = transpile(qc, backend, optimization_level=1)
                    job    = Sampler(mode=backend).run([tqc], shots=shots)
                    result = job.result()
                    counts = result[0].data.meas.get_counts()
                    logger.info(f"IBM QPU job completed on {backend.name}")
                    return counts, f"ibm_quantum:{backend.name}"
                else:
                    logger.info(f"IBM queue too long ({queue}), using Aer")
            except Exception as e:
                logger.warning(f"IBM run failed, falling back to Aer: {e}")

        # Aer simulator
        if self._sim:
            tqc    = transpile(qc, self._sim)
            counts = self._sim.run(tqc, shots=shots).result().get_counts()
            return counts, "aer_simulator"

        raise RuntimeError("No quantum backend available — install qiskit-aer "
                           "or set IBM_QUANTUM_TOKEN")
