# Wisdom Component Audit

**Scope:** source inspection of the current `wisdom/foundation-audit` branch, including one-time HUD pairing, owner voice-command verification, and Linux user-service setup.

**Important:** This is a source-level audit, not a claim that the laptop agent was installed or exercised on a real Windows/Linux machine. The latest completed CI run passed 68 unit/runtime tests, including live FastAPI test-client checks for HUD pairing and session enforcement; those tests do not establish that the device agent, GUI automation, camera, microphone, ADB, ngrok tunnel, or deployment work end to end.

## Findings

| Component | Status | Evidence | Practical impact |
|---|---|---|---|
| Central agent tool registry | **Working, limited scope** | `backend/agents/tools.py:521-563`; `backend/orchestrator.py:2900+` | Registered tools cover web search, URL fetch, workspace read/write/list, Python (disabled), and calculation. Laptop actions are not registered in this executor, but a separate dedicated device-intent path (`_execute_device_action`) does plan and forward actions to the local agent. The two execution paths are not yet unified. |
| Local laptop/phone agent | **Implemented, runtime unverified** | `wisdom_agent.py:938+`, `4882-5020` | A substantial local FastAPI agent exists with app, file, process, GUI, screenshot, vision and ADB actions. It needs a real-machine smoke test and a stable backend integration path. |
| Local agent startup/setup | **Windows and Linux installers committed; physical runtime tests pending** | `WISDOM_AGENT_SETUP.bat`, `WISDOM_AGENT_SETUP_LINUX.sh`, `requirements-device.txt` | Windows setup uses a checkout-relative virtual environment and per-user startup. Linux/Omarchy setup creates a venv and a user-level systemd service without root. Both remain source/CI validated, not physically exercised on the target laptop. |
| Device-agent transport and action dispatch | **Capability manifest + plan validation committed; transport redesign pending** | `wisdom_agent.py` `/capabilities` and `/action`; `backend/orchestrator.py::_execute_device_action` | The local agent exposes its actual 94 laptop and 23 phone actions in an authenticated manifest. The backend fetches it before planning, injects the exact action list into the model prompt, validates every step before executing any step, limits plans to 25 steps, clamps retry/delay values, and rejects unsupported targets/actions. Existing ngrok/shared-secret registration is still a single-device transport and needs per-device identity, revocation and reconnect/heartbeat. |
| Backend registration config | **Patched; live registration not yet exercised** | `wisdom_agent.py` config and `auto_register_backend()` | Registration now honors explicit `BACKEND_URL` and falls back to the already-loaded `WISDOM_BACKEND_URL` configuration. A successful registration still depends on a configured shared secret, reachable backend, and working ngrok tunnel. |
| Device-agent listener and HUD | **One-time local-console browser pairing committed; device enrollment remains outstanding** | `wisdom_agent.py` pairing/session helpers and HUD routes | Listener binds to loopback by default. `/hud` accepts a high-entropy code printed in the local terminal; it expires after 15 minutes and is consumed once. It establishes an 8-hour signed HttpOnly, SameSite=Strict cookie. Protected HUD, memory, history, learning and Canva management routes require the session. The backend/device transport still uses one shared secret rather than per-device revocable credentials. |
| Voice biometrics | **Fail-closed and wired into the local wake-word command path; runtime enrollment pending** | `voice_biometrics.py`; `wisdom_agent.py::_orb_authorize_voice_command`; `tests/test_voice_biometrics.py`; `tests/test_device_agent_security_source.py` | The recorded command audio must match an enrolled `owner` profile before transcription is sent to the backend. Missing module, unavailable Resemblyzer, empty enrollment, invalid audio or verification errors deny the voice command. Other typed/chat paths are unaffected. This does not yet add role-aware family/friend permissions or spoof/liveness detection. |
| Vision / screen capture | **Explicit opt-in and route-auth patch committed; device validation pending** | `vision_module.py`; `wisdom_agent.py` vision startup and routes | Camera/screen background loops no longer start automatically at agent boot. Authenticated `/vision/start` and `/vision/stop` routes control background capture; query/context routes now require the device secret. Optional OpenCV, Ultralytics, NumPy, MSS and HTTPX dependencies can still disable individual paths. On-demand screen capture occurs only after an authenticated query request. |
| Voice input endpoint | **Provider-dependent** | `backend/routers/transcribe.py` | Transcription requires a configured Groq key; without it the endpoint returns 503. This is not an offline/local speech path. |
| Python execution in central agent | **Disabled by design** | `backend/agents/tools.py:427-482`, `521-557` | The registry marks execution restricted and describes it as disabled. Regex filtering is not a security sandbox; enable only after OS/container isolation and resource limits are tested. |
| Dependency installation | **Core, device and optional voice dependencies separated** | `requirements.txt`, `requirements-device.txt`, `requirements-voice.txt`, Windows/Linux setup scripts | Device setup installs the base local agent. The optional voice stack (Resemblyzer/PyTorch, audio capture, wake-word and TTS packages) is separate to avoid a large mandatory install. Physical Windows/Linux install tests are still outstanding. |
| Documentation identity | **Stale** | `README.md` | README still calls the project “SENTIENT AI v2” and contains a clone URL using `your-username/sentient-ai-v2`; it does not describe the current Wisdom architecture or local agent setup. |

## What the current CI does and does not prove

- The feature branch's current unit-test workflow includes source-level security checks for the local device agent and HUD session; see the latest CI run linked from PR #1.
- Those tests cover memory recovery, goal tracking, world-model behavior, decision ranking, tool selection, loop detection and execution verification.
- They do **not** exercise the local FastAPI device agent on Windows/Linux, GUI input, real screen capture, camera access, ADB connectivity, ngrok registration, speech transcription against Groq, or a complete request from the central agent through to a laptop action.
- Therefore, “CI green” must not be described as “Jarvis works on the laptop.”

## Recommended repair order

1. **Finish installation validation:** run the Windows and Omarchy/Linux setup scripts on the actual laptop; validate GUI/screen permissions and microphone access. The authenticated `/capabilities` manifest already reports implemented actions and optional dependency readiness.
2. **Replace fragile device registration:** heartbeat/re-registration now recovers the active ngrok URL after backend restarts, but the design is still one shared-secret/one-active-device. Move to per-device identity, revocable credentials, multi-device support and reconnect health.
3. **Unify the existing laptop-action path with the central agent:** the live device manifest now drives planning and rejects unsupported actions before execution. Next connect this path to the central agent's decision/execution loop while preserving the existing local action implementations.
4. **Finish voice and vision behavior:** the local wake-word loop now verifies the recorded command against an enrolled owner profile before transcription; install the optional Resemblyzer stack and test real enrollment/matching. Vision background capture is opt-in and its sensitive routes require the device secret. Next validate real capture status, dependency diagnostics, and spoof/liveness resistance.
5. **Add end-to-end smoke tests:** local agent health, authentication, harmless file action, screenshot capability, disconnected-device behavior, and Windows/Linux startup. Keep OS-specific tests in appropriate CI jobs.
6. **Refresh documentation and dependency groups:** distinguish core backend, Windows device, Linux device, vision, voice and optional phone/ADB installs.


## Third-party candidate audit (30 November 2026)

This checks project health and integration suitability, not a guarantee that every optional plugin or data source works in our environment.

| Candidate | Current status | Decision for Wisdom |
|---|---|---|
| OpenClaw | **Active, but not a drop-in brain.** The project published v2026.11.10 on 25 Nov 2026. Its install docs require Node 24/26; source builds require a 4352 MiB Node heap, and its Linux AppImage release artifact is 476 MB. | Keep as a reference / optional sidecar candidate only. Do not replace Wisdom's existing orchestrator or duplicate the device agent before testing a minimal integration. Prefer the prebuilt installer over source build on modest hosts. |
| Flowsint | **Active, but a specialized OSINT platform.** Latest release found was v1.2.12 (26 Aug 2026). Its quickstart requires Docker, Docker Compose, Make and Git; some enrichers need API keys. | Good candidate for an optional investigations workspace, not a core Jarvis dependency. Test a local Docker deployment and the exact enrichers needed before connecting it. |
| OpenBB | **Transitioning stewardship; not a safe default dependency.** OpenBB announced a wind-down of commercial operations; on 5 Nov 2026 OpenBQ said it was taking stewardship of ODP and Copilot, while Workspace was transitioning to FINOS as FINOS Workspace. | Do not build core Aladdin-style capabilities around the old OpenBB commercial workspace or assume a single supported turnkey stack. Reassess the OpenBQ/FINOS projects individually after their governance and release paths stabilize. |
| Graphiti | **Active, but breaking storage changes matter.** v0.32.1 was released 24 Nov 2026; v0.32.0 removed the Kuzu driver and added an embedded Relate driver. | Do not follow older Kuzu-based tutorials. Wisdom already has a lightweight SQLite temporal world model; only adopt Graphiti if a tested graph-store integration provides a measurable benefit. |
| OpenAI Whisper | **Mature, slow-release project.** Latest GitHub release found was v20250625 (26 Jun 2025). | Not abandoned based on this evidence, but treat as a stable optional offline STT engine rather than assuming rapid feature development. Benchmark CPU latency and memory before shipping it on the laptop. |
| Piper TTS | **Use the maintained successor, not the archived original.** `rhasspy/piper` was archived 6 Oct 2025. The successor `OHF-Voice/piper1-gpl` has v1.8.0 (4 Sep 2026). Its engine is GPL-3.0-or-later, and each voice has a separate model/data license; some popular voices exclude commercial use. | Reject old setup guides pointing to `rhasspy/piper`. If using Piper, use OHF-Voice and select a voice only after checking its MODEL_CARD and redistribution/commercial terms. |
| Playwright | **Actively maintained.** The npm registry showed 1.65.1 as latest and a 1.66 alpha stream; GitHub listed v1.65.0 on 5 Nov 2026. | Recommended for deterministic browser automation and tests. It complements, rather than replaces, the existing vision-based GUI agent. Pin a stable version and run browser smoke tests. |
| OpenCV | **Actively maintained.** The official release page lists OpenCV 5.1.0 dated 20 Nov 2026, as well as 5.0.0 and 4.14.0. | Safe candidate for local computer vision, but avoid blindly installing the newest major version into the existing vision module. Test its APIs and wheels against the pinned Python/NumPy stack first. |

### External sources checked

- OpenClaw releases: https://github.com/openclaw/openclaw/releases
- OpenClaw installation requirements: https://github.com/openclaw/openclaw/blob/main/docs/install/index.md
- Flowsint releases: https://github.com/reconurge/flowsint/releases
- Flowsint quickstart: https://github.com/reconurge/flowsint/blob/main/docs/getting-started/quickstart.mdx
- OpenBQ stewardship announcement: https://openbq.org/news/a-new-home-for-openbb-projects.html
- OpenBB GitHub organization notice: https://github.com/OpenBB-finance
- Graphiti releases: https://github.com/getzep/graphiti/releases
- Whisper releases: https://github.com/openai/whisper/releases
- Archived Piper: https://github.com/rhasspy/piper
- Maintained Piper successor and licensing: https://github.com/OHF-Voice/piper1-gpl and https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md
- Piper commercial voice list: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md
- Playwright releases: https://github.com/microsoft/playwright/releases
- OpenCV releases: https://opencv.org/releases/

## Acceptance criteria

A component is considered **working** only after its installation path succeeds and a representative operation is executed successfully on the target platform. Import success, a README claim, a green unrelated unit-test suite, or a route existing in source is not sufficient.


## Remaining device-agent exposure (not yet repaired)

The source scan also found routes that are still unauthenticated. Because the current ngrok design forwards the whole FastAPI service, loopback binding alone does **not** make these routes private when the tunnel is active.

| Route | Current behavior | Risk / next action |
|---|---|---|
| `/canva/auth`, `/canva/status` | Now require the authenticated HUD session. | OAuth callback remains reachable to Canva; callback exchanges only the exact initiating PKCE state. |
| `/`, `/hud`, `/canva/callback` | Health, static HUD HTML and OAuth callback. | Review individually; callback must remain reachable for OAuth but must validate state. |

The listed HUD, memory, history, learning-stat and Canva management routes are protected by an expiring signed HttpOnly HUD cookie; the Canva OAuth callback remains public by necessity and now accepts only its exact PKCE state. Regression tests check route authentication and strict state matching. Other informational routes not listed here still need review. The current shared-secret model is not equivalent to per-device pairing, device revocation or a full threat-model review. Do not describe the whole device agent as fully secured.


## HUD session security

- `/hud` is a login page, not the dashboard itself.
- The owner enters a high-entropy, one-time pairing code printed only in the local agent terminal. It expires after 15 minutes and is consumed on the first successful exchange; the long-lived device secret is never sent through the browser login form.
- Successful pairing sets an 8-hour signed HMAC cookie with HttpOnly and SameSite=Strict attributes; HTTPS requests receive Secure cookies.
- `/hud/app`, `/hud/data`, `/admin/learning_stats`, `/memory/stats`, `/memory/context`, `/memory/export_finetune` and `/task/history` require the signed session.
- Logout clears the cookie. Rotating the device secret invalidates previously signed sessions.
- This is a one-time local-console pairing flow for a browser session, not a device enrollment/revocation protocol. The agent-to-backend shared-secret design remains separate, and rotating that secret invalidates existing signed sessions.
- Tests are source-level invariants; live browser, ngrok and CSRF integration testing remains pending.


## Canva OAuth repair

- Starting Canva OAuth and checking connection status now require the authenticated HUD browser session.
- The provider callback remains reachable without a HUD cookie so Canva can redirect to it.
- OAuth code exchange now consumes only the verifier indexed by the exact returned state. The previous fallback that selected the most recent verifier when state did not match was removed; concurrent flows cannot silently exchange against another pending verifier.
- OAuth error text is HTML-escaped before rendering.
- Source-level regression tests cover route protection and absence of the PKCE fallback. A live Canva OAuth round-trip still requires configured Canva credentials and has not been exercised in CI.


## Live device capability manifest and plan validation

- Local `GET /capabilities` is protected by the device secret and reports platform, implemented laptop/phone action names and optional feature availability.
- The manifest is built from the local action implementation's supported action set; grouped actions such as mute/unmute/toggle are explicitly included.
- The central orchestrator fetches this manifest before asking a model to plan a laptop/phone task and inserts the live action names into its planning prompt.
- The full proposed plan is validated before the first action: no more than 25 steps, known device target, phone only when the user explicitly mentions phone/mobile, action name present in the live manifest, params must be an object, retries clamped to 1–3 and inter-step delay clamped to 0–10 seconds.
- This does not impose a new blanket approval layer on valid owner-requested actions. It prevents stale/invented tool names and malformed plans from being dispatched.
- Current tests verify source-level invariants. A live request through the backend to a running Windows/Omarchy agent remains untested.


## Public health endpoint and runtime capability reporting

- The unauthenticated root health route now returns only service status, platform and the authenticated capability-manifest route. It no longer returns process names, detailed capability lists or ADB state.
- The authenticated capability manifest distinguishes actual optional dependency readiness: camera capture (OpenCV), screen capture (MSS), object detection (YOLO + NumPy), vision provider key presence, and Resemblyzer availability. A module import alone is no longer reported as proof that the capability is usable.
- This remains a dependency/readiness report, not a substitute for exercising a real camera, microphone, screen or Android device.


## Linux / Omarchy local-agent installation

- Added `WISDOM_AGENT_SETUP_LINUX.sh` for a per-user installation from the repository checkout.
- Creates an isolated `.venv`, installs the minimal device requirements, prompts for the shared backend/device secret without echoing it, and stores config under `~/.config/wisdom-agent/agent.env` with mode 0600.
- The optional local voice stack is installed separately with `./.venv/bin/python -m pip install -r requirements-voice.txt`; then enroll the owner from the checkout with `./.venv/bin/python -c "import voice_biometrics as v; v.interactive_enroll('Owner', role='owner')"`. Voice commands remain locked until an owner profile is enrolled and verification is available.
- Installs a user-level `systemd` service with restart-on-failure and journald logs; imports the active desktop environment variables for display access.
- No root privileges are required. The installer checks for a running systemd user session and validates Linux/Python prerequisites.
- CI runs `bash -n` and unit tests for the installer. This is not a substitute for testing on the user's actual Omarchy/Wayland session; GUI automation may need desktop-specific permissions and APIs.


## Device registration recovery

- After the initial successful /admin/agent-register, the local agent starts a daemon heartbeat that re-registers its current ngrok URL every 60 seconds by default (AGENT_HEARTBEAT_SECONDS, minimum 30 seconds).
- This restores the in-memory backend URL after a backend process restart without requiring the laptop agent to restart.
- Temporary registration failures are logged and retried on the next interval; they do not terminate the local agent.
- This remains a single active device URL and shared-secret registration design. It is not yet multi-device identity, per-device revocation, or a cryptographically separate device credential system.


## Optional local capability dependencies

- Base device install now includes NumPy so capability checks and voice-module imports can initialize consistently.
- Camera and screen capture: install `requirements-vision.txt` (OpenCV headless + MSS).
- YOLO object detection: install `requirements-object-detection.txt`; this pulls in Ultralytics and PyTorch and can consume substantial disk/bandwidth, so it is intentionally separate.
- Voice biometrics: install `requirements-voice.txt`; Resemblyzer brings PyTorch and audio dependencies. Linux may also need system audio libraries and a working microphone/desktop audio session.
- Optional groups are not installed automatically by either platform installer to avoid unexpectedly large downloads on low-storage or CPU-only machines.


## Device execution I/O and provider credential handling

- The asynchronous device-action path now uses awaited HTTPX AsyncClient requests for device capability discovery, remote planner-provider calls and action dispatch instead of blocking synchronous HTTP calls inside the async orchestrator method.
- The Gemini planner fallback sends its API key in the x-goog-api-key request header rather than the URL query string, avoiding credential exposure through URL logs.
- CI source regression tests assert that device planning/dispatch remains async and that the Gemini key is not embedded in the request URL.


## Public chat device-control boundary

- The public /chat and /chat/stream endpoints now reject agent_mode=true unless the request carries a valid owner browser session or the local device process authenticates with X-Device-Control-Secret matching WISDOM_AGENT_SECRET.
- Browser login uses the separate DEVICE_CONTROL_KEY to mint an 8-hour signed HttpOnly + SameSite=Strict cookie. The frontend prompts for this key only when it detects a device action; it does not embed or store WISDOM_AGENT_SECRET.
- The local voice orb sends its device secret from process memory, so local voice control remains available without placing the shared secret in browser code.
- Normal non-agent chat remains available without device-control login. Runtime tests cover unauthenticated rejection, successful owner-session access, local-agent secret access, cookie expiry/tampering, logout, and frontend secret non-exposure.
- This is the required owner boundary for the current single-device deployment. A full multi-device registry and per-device revocation remain future work.


## Agent progress stream access control

- Removed the hardcoded `wisdom-secret-change-me` fallback from the progress ingest route. Missing device secret now fails closed with HTTP 503; mismatches return HTTP 401 using constant-time comparison.
- Progress status and SSE stream endpoints now require the owner browser session or local device-control secret. This prevents public visitors from reading file paths, task descriptions, or other private progress events.
- Runtime tests cover ingest authentication and owner gating for status/stream.


## Emergency API controls

- Removed the default `change_me` credential from `/kill` and `/restore`; both require configured `KILL_SECRET` and fail closed when it is absent.
- Added constant-time comparison, a dedicated `X-Kill-Secret` header (legacy query parameter retained for compatibility), and runtime tests for disabled, invalid, valid and restore paths.


## Runtime health accuracy

- `/health` now checks the same runtime-first registered-agent URL source used by the orchestrator, rather than only checking the static DEVICE_AGENT_URL environment variable. A device that self-registers at runtime is therefore reflected as connected without requiring a redeploy.


## Connected account action gate

- `POST /images/send_to_canva` now requires the owner device-control session before it can publish a design into a connected Canva account.
- The frontend prompts for the owner key before the Canva push action; it does not send the device-agent secret. Runtime tests cover rejection without an owner session.


## Connected integrations owner gate

- Added a router-level owner-session dependency for account-backed connectors, OAuth initiation and connection-status inspection.
- Kept the connector catalog and explicitly public-data lookups available without login; these do not act on connected personal accounts.
- The frontend now authenticates before opening the Connectors panel. Runtime tests verify account-backed connector requests are rejected anonymously while the public connector catalog remains accessible.


## Image provider cost boundary

- All provider-backed image POST operations now require owner authentication. Static style/theme/provider metadata remains public.
- Frontend image generation and upscale flows request the same short-lived owner session used for device actions. This prevents anonymous visitors from spending the owner's configured image-provider credits.


## Provider-backed code generation boundary

- Added the owner session dependency to `/generate/project`, which makes external model-provider calls and returns generated project archives.
- The frontend authenticates before invoking the server-side ZIP generation fallback; client-side ZIP assembly of already available code remains local.


## Shared memory API owner gate

- Protected document ingestion and memory-count endpoints with the owner session. This prevents unauthenticated visitors from writing into the shared knowledge base or inspecting personal memory activity.
- Runtime tests verify both routes reject anonymous requests.


## Quantum job owner gate

- Protected quantum job submission, cancellation, status, results and job-history endpoints with the owner session. Static backend/task metadata remains public.
- Runtime tests cover anonymous rejection and public metadata access.


## Locked-command UX

- If the owner cancels or fails device-control login, the frontend stops the command and explicitly tells the user that no computer action was sent. It does not silently downgrade the device command to ordinary chat.
