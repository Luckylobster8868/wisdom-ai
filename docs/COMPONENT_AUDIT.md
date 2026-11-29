# Wisdom Component Audit

**Scope:** source inspection of `wisdom/foundation-audit` at `edcf5344658a73fd5dcb9d288d4648eef09b1a67`.

**Important:** This is a source-level audit, not a claim that the laptop agent was installed or exercised on a real Windows/Linux machine. The latest CI run at the time of this audit passed the Python unit-test job (37 tests); those tests do not establish that the device agent, GUI automation, camera, microphone, ADB, ngrok tunnel, or deployment work end to end.

## Findings

| Component | Status | Evidence | Practical impact |
|---|---|---|---|
| Central agent tool registry | **Working, limited scope** | `backend/agents/tools.py:521-563`; `backend/orchestrator.py:2900+` | Registered tools cover web search, URL fetch, workspace read/write/list, Python (disabled), and calculation. Laptop actions are not registered in this executor, but a separate dedicated device-intent path (`_execute_device_action`) does plan and forward actions to the local agent. The two execution paths are not yet unified. |
| Local laptop/phone agent | **Implemented, runtime unverified** | `wisdom_agent.py:938+`, `4882-5020` | A substantial local FastAPI agent exists with app, file, process, GUI, screenshot, vision and ADB actions. It needs a real-machine smoke test and a stable backend integration path. |
| Local agent startup/setup | **Stale / non-portable** | `WISDOM_AGENT_SETUP.bat` | Hardcodes `C:\\proi\\WISDOM_AI\\wisdom_ai`, requires administrator elevation, and writes a startup task/URL protocol using that fixed path. This will fail on a normal clone in a different directory. |
| Device-agent transport | **Fragile / needs redesign** | `wisdom_agent.py:5172-5193`, `5032-5080` | Relies on an optional ngrok tunnel to expose a laptop service publicly. Without pyngrok or a working tunnel, remote access is unavailable. Registration uses a shared secret and a single process-global device URL. |
| Backend registration config | **Configuration mismatch** | `wisdom_agent.py:90-92`, `5032-5060` | A `BACKEND_URL` local variable is populated from `WISDOM_BACKEND_URL`, but registration separately reads the environment variable `BACKEND_URL`. Setting only the documented `WISDOM_BACKEND_URL` may not be honored by registration. |
| Device-agent listener | **Security hardening needed** | `wisdom_agent.py:94-95`, `5721` | Binds to `0.0.0.0` and enables wildcard CORS. The shared-secret check protects selected action routes, but the service has no device identity/session model and exposes additional unauthenticated informational/UI routes. |
| Voice biometrics | **Unsafe fail-open behavior** | `voice_biometrics.py:279-309` | Returns `authorized=True` when Resemblyzer is unavailable or no voice profiles exist. It must never be treated as an authorization boundary in this state. Voice similarity also should not be the sole factor for high-impact actions. |
| Vision / screen capture | **Partially implemented; dependency and privacy sensitive** | `vision_module.py:59-80`, `186-220`, `289-320`, `450-483`; `wisdom_agent.py:111-122` | OpenCV, Ultralytics, NumPy, MSS and HTTPX are optional. Missing packages disable specific paths. The local agent starts camera and periodic screen observation automatically when the module imports successfully; this needs explicit, visible user control and a clear capture/retention policy. |
| Voice input endpoint | **Provider-dependent** | `backend/routers/transcribe.py` | Transcription requires a configured Groq key; without it the endpoint returns 503. This is not an offline/local speech path. |
| Python execution in central agent | **Disabled by design** | `backend/agents/tools.py:427-482`, `521-557` | The registry marks execution restricted and describes it as disabled. Regex filtering is not a security sandbox; enable only after OS/container isolation and resource limits are tested. |
| Dependency installation | **Incomplete for device capabilities** | `requirements.txt`, `wisdom_agent.py:24-27` | Core requirements do not install all optional device/voice/vision dependencies. The local agent's docstring lists a separate manual install command, so a standard project install does not produce the advertised full capability set. |
| Documentation identity | **Stale** | `README.md` | README still calls the project “SENTIENT AI v2” and contains a clone URL using `your-username/sentient-ai-v2`; it does not describe the current Wisdom architecture or local agent setup. |

## What the current CI does and does not prove

- The feature branch's latest recorded unit-test workflow passed 37 tests.
- Those tests cover memory recovery, goal tracking, world-model behavior, decision ranking, tool selection, loop detection and execution verification.
- They do **not** exercise the local FastAPI device agent on Windows/Linux, GUI input, real screen capture, camera access, ADB connectivity, ngrok registration, speech transcription against Groq, or a complete request from the central agent through to a laptop action.
- Therefore, “CI green” must not be described as “Jarvis works on the laptop.”

## Recommended repair order

1. **Make local installation reproducible:** remove the hard-coded path, add a platform-aware setup, install/validate capability dependencies, and provide a diagnostic command that reports exactly which features are available.
2. **Replace fragile device registration:** use an authenticated outbound device connection or a deliberately configured tunnel, with per-device identity, revocable credentials, health/heartbeat and reconnect handling. Do not make the laptop service publicly reachable by default.
3. **Unify the existing laptop-action path with the central agent:** preserve `_execute_device_action` and the existing local action implementations, but expose a typed capability manifest and let the central agent select/dispatch those capabilities through one executor. Avoid duplicating or discarding the substantial existing laptop agent.
4. **Repair voice and vision behavior:** fail closed for authentication, make camera/screen capture opt-in and visible, and report missing providers/dependencies as unavailable rather than silently pretending the feature is active.
5. **Add end-to-end smoke tests:** local agent health, authentication, harmless file action, screenshot capability, disconnected-device behavior, and Windows/Linux startup. Keep OS-specific tests in appropriate CI jobs.
6. **Refresh documentation and dependency groups:** distinguish core backend, Windows device, Linux device, vision, voice and optional phone/ADB installs.

## Acceptance criteria

A component is considered **working** only after its installation path succeeds and a representative operation is executed successfully on the target platform. Import success, a README claim, a green unrelated unit-test suite, or a route existing in source is not sufficient.
