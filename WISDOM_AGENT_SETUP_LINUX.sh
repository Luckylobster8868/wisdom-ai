#!/usr/bin/env bash
set -Eeuo pipefail

# Install Wisdom's local device agent as a per-user systemd service.
# Run from the repository checkout: bash ./WISDOM_AGENT_SETUP_LINUX.sh

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
AGENT="$PROJECT_DIR/wisdom_agent.py"
REQ="$PROJECT_DIR/requirements-device.txt"
VENV="$PROJECT_DIR/.venv"
SERVICE_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/wisdom-agent"
ENV_FILE="$CONFIG_DIR/agent.env"
SERVICE_FILE="$SERVICE_DIR/wisdom-agent.service"

if [[ ! -f "$AGENT" || ! -f "$REQ" ]]; then
  echo "Run this script from a complete Wisdom repository checkout." >&2
  exit 1
fi
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This installer supports Linux only." >&2
  exit 1
fi
if ! command -v systemctl >/dev/null || ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "A running systemd user session is required (standard on Omarchy)." >&2
  exit 1
fi
if ! command -v python3 >/dev/null; then
  echo "Install Python 3 first (for Arch/Omarchy: sudo pacman -S python python-pip)." >&2
  exit 1
fi

echo "Wisdom checkout: $PROJECT_DIR"
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$REQ"

mkdir -p "$CONFIG_DIR" "$SERVICE_DIR"
chmod 700 "$CONFIG_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
  echo
  echo "Enter the same shared agent secret configured on your Wisdom backend."
  read -r -s -p "WISDOM_AGENT_SECRET: " DEVICE_SECRET
  echo
  if [[ -z "$DEVICE_SECRET" ]]; then
    echo "A non-empty WISDOM_AGENT_SECRET is required; setup cancelled." >&2
    exit 1
  fi
  read -r -p "Wisdom backend URL [https://wisdom-ai-99q1.onrender.com]: " BACKEND
  BACKEND="${BACKEND:-https://wisdom-ai-99q1.onrender.com}"
  read -r -s -p "NGROK_TOKEN (optional; press Enter to skip): " NGROK
  echo
  {
    printf 'WISDOM_AGENT_SECRET=%s\n' "$DEVICE_SECRET"
    printf 'WISDOM_BACKEND_URL=%s\n' "$BACKEND"
    if [[ -n "$NGROK" ]]; then printf 'NGROK_TOKEN=%s\n' "$NGROK"; fi
  } > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  unset DEVICE_SECRET NGROK
else
  chmod 600 "$ENV_FILE"
  echo "Keeping existing private config: $ENV_FILE"
fi

cat > "$SERVICE_FILE" <<EOF
[Unit]
Description=Wisdom local device agent
After=default.target graphical-session.target
Wants=graphical-session.target

[Service]
Type=simple
WorkingDirectory="$PROJECT_DIR"
EnvironmentFile="$ENV_FILE"
Environment=PYTHONUNBUFFERED=1
ExecStart="$VENV/bin/python" "$AGENT"
Restart=on-failure
RestartSec=5
TimeoutStopSec=15

[Install]
WantedBy=default.target
EOF

# Import the current desktop session variables so GUI/screen tools can attach
# to the logged-in user's display. Missing variables are harmless.
for name in DISPLAY WAYLAND_DISPLAY XAUTHORITY DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR; do
  if [[ -n "${!name:-}" ]]; then export "$name"; fi
done
systemctl --user import-environment DISPLAY WAYLAND_DISPLAY XAUTHORITY DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR 2>/dev/null || true
systemctl --user daemon-reload
systemctl --user enable --now wisdom-agent.service

echo
echo "Wisdom Agent installed and started as a per-user service."
echo "Status:  systemctl --user status wisdom-agent"
echo "Logs:    journalctl --user -u wisdom-agent -f"
echo "Stop:    systemctl --user disable --now wisdom-agent"
echo "Config:  $ENV_FILE (permissions 600)"
echo
echo "Note: GUI automation on Wayland may require desktop-specific permissions."
echo "The service and API can run even if some GUI/vision dependencies are unavailable."
