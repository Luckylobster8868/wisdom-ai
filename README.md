# Wisdom AI

Wisdom is a self-hosted AI assistant with a central reasoning backend and a local device agent. The backend handles conversation, memory, planning and provider routing; the local agent performs owner-requested actions on the connected computer and Android device.

## Architecture

- **Backend:** FastAPI, provider routing, knowledge and temporal world models, episodic memory, goal and decision engines, task planning.
- **Local device agent:** FastAPI service on the user's computer; exposes laptop actions and Android ADB actions.
- **HUD:** Local browser dashboard with one-time console pairing and an expiring HttpOnly session cookie.
- **Voice:** Optional wake listener and owner-speaker verification. Voice commands stay locked until an owner profile is enrolled and verification dependencies are available.
- **Vision:** Optional camera/screen capture and optional YOLO object detection. Capture is opt-in, not started automatically at boot.

## Run the backend

Use Python 3.11 or newer.

```bash
git clone https://github.com/Luckylobster8868/wisdom-ai.git
cd wisdom-ai
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and configure at least:

- `GROQ_API_KEY` (or another supported model provider)
- `ADMIN_SECRET` (long, random admin credential)
- `WISDOM_AGENT_SECRET` (long, random shared credential; must match the local agent)
- `DEVICE_CONTROL_KEY` (a different long, random owner-only key; never put it in frontend code)
- `KILL_SECRET` (a separate random value for the emergency kill/restore endpoints)

Generate a fresh value for each secret; do not reuse one value across settings:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Run that command three or four times and copy each output to its matching backend environment variable. Copy only `WISDOM_AGENT_SECRET` to the local device agent configuration. For Render, set backend values in the service's Environment dashboard; the repository's local `.env` file is not uploaded automatically.

Start the API:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

API health and interactive docs are available at `/health` and `/docs` while the backend is running.

## Connect your computer

The device agent runs on the computer you want Wisdom to control. Keep the backend and device agent on matching `WISDOM_AGENT_SECRET` values. Browser-initiated device actions ask for `DEVICE_CONTROL_KEY` once and exchange it for an 8-hour HttpOnly owner session; the browser never receives the device-agent secret.

### Windows

1. Open the repository folder.
2. Configure `WISDOM_AGENT_SECRET`, `WISDOM_BACKEND_URL` (or `BACKEND_URL`) and, if using a tunnel, `NGROK_TOKEN` in the local `.env`.
3. Run `WISDOM_AGENT_SETUP.bat`.
4. The installer creates a repository-local `.venv`, installs `requirements-device.txt`, registers per-user startup and starts the agent.

### Linux / Omarchy

```bash
bash ./WISDOM_AGENT_SETUP_LINUX.sh
```

The installer creates a repository-local `.venv`, stores device configuration in `~/.config/wisdom-agent/agent.env` with owner-only permissions, and installs a per-user systemd service.

Useful service commands:

```bash
systemctl --user status wisdom-agent
journalctl --user -u wisdom-agent -f
systemctl --user disable --now wisdom-agent
```

On Wayland, GUI automation and screen capture depend on compositor permissions and installed optional dependencies. The agent API can run even when some GUI features are unavailable.

### Android phone

Install Android platform tools and enable ADB debugging on the phone. Connect it to the same trusted network or USB and confirm it appears in `adb devices`. Phone actions are dispatched through the computer's local agent; the backend does not directly control the phone over the internet.

## Optional capabilities

The base device install is intentionally small. Install only the features you need:

| Capability | Install |
|---|---|
| Camera + screen capture | `python -m pip install -r requirements-vision.txt` |
| YOLO object detection | `python -m pip install -r requirements-object-detection.txt` |
| Wake listener, speech and owner voice verification | `python -m pip install -r requirements-voice.txt` |

YOLO and Resemblyzer install PyTorch and can require substantial disk space. Linux audio features may also need PortAudio and a working microphone/audio session. After installing voice dependencies, enroll the owner profile:

```bash
python -c "import voice_biometrics as v; v.interactive_enroll('Owner', role='owner')"
```

Voice commands are deliberately denied when the verifier is unavailable or no owner profile is enrolled.

## Security and operational notes

- Never commit `.env`, device secrets, provider keys, or voice-profile data.
- The local agent binds to loopback by default; the optional ngrok tunnel is used for backend-to-device connectivity.
- The HUD pairing code is printed to the local agent console, is one-use and expires. The browser receives an expiring HttpOnly session, not the long-lived device secret.
- Device registration refreshes periodically so a backend process restart does not permanently lose the active device URL.
- The current registration design supports one active device URL and a shared secret. It is not yet a multi-device registry with per-device revocation.
- The agent can control files, processes, applications, terminal commands and GUI input. Run it only on devices you own or are authorized to administer, and protect the backend/device secret.
- Automated CI covers unit and source-level checks. It does not replace testing on your actual Windows, Linux/Wayland, microphone, camera or Android hardware.

## Development checks

```bash
python -m unittest discover -s tests -v
bash -n WISDOM_AGENT_SETUP_LINUX.sh
```

Development work currently happens on `wisdom/foundation-audit`. Changes are reviewed through the draft pull request; they are not automatically merged or deployed.
