#!/usr/bin/env bash
# WISDOM — always-on private model server for an Oracle Cloud Always Free Ubuntu ARM VM.
# Installs Ollama + Tailscale. The model is reachable ONLY from your own devices (tailnet).
#
# UNTESTED ON A LIVE VM (written without access to Oracle/Tailscale). Read it once, run it, then
# do the verification steps at the end. Run as a normal sudo-capable user:  bash setup.sh
#
#   FAST_MODEL=qwen3:4b SMART_MODEL=qwen3:8b bash setup.sh      # override models
set -euo pipefail

FAST_MODEL="${FAST_MODEL:-qwen3:4b}"
SMART_MODEL="${SMART_MODEL:-}"          # empty = skip (2 OCPU / 12 GB boxes: start with the fast one only)
SWAP_GB="${SWAP_GB:-4}"

echo "==> System update"
sudo apt-get update -y && sudo apt-get install -y curl ca-certificates iptables-persistent

if ! swapon --show | grep -q .; then
  echo "==> Adding ${SWAP_GB}G swap (safety net so the OOM killer doesn't take the model down)"
  sudo fallocate -l "${SWAP_GB}G" /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "==> Tailscale (private WireGuard mesh; free for personal use)"
command -v tailscale >/dev/null || curl -fsSL https://tailscale.com/install.sh | sh
if ! tailscale ip -4 >/dev/null 2>&1; then
  echo ">>> A login URL will print below. Open it on your laptop/phone and approve this machine."
  sudo tailscale up --hostname=wisdom-brain
fi
TS_IP="$(tailscale ip -4 | head -n1)"
echo "    tailnet IP: ${TS_IP}"

echo "==> Ollama"
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/wisdom.conf >/dev/null <<CONF
[Unit]
After=tailscaled.service network-online.target
Wants=tailscaled.service
[Service]
# Listen on the tailnet address only (never 0.0.0.0 on a public VM)
Environment="OLLAMA_HOST=${TS_IP}:11434"
# Keep the model resident: no cold-start lag, and a busy-looking VM is not an "idle" VM
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Restart=always
RestartSec=5
CONF
sudo systemctl daemon-reload && sudo systemctl enable --now ollama

# OCI Ubuntu images ship iptables rules that reject everything except SSH; allow tailnet traffic only.
if ! sudo iptables -C INPUT -i tailscale0 -j ACCEPT 2>/dev/null; then
  sudo iptables -I INPUT -i tailscale0 -j ACCEPT
  sudo netfilter-persistent save
fi

echo "==> Pulling models (several GB; be patient)"
export OLLAMA_HOST="${TS_IP}:11434"
for i in $(seq 1 20); do ollama list >/dev/null 2>&1 && break || sleep 3; done
ollama pull "${FAST_MODEL}"
[ -n "${SMART_MODEL}" ] && ollama pull "${SMART_MODEL}"
ollama run "${FAST_MODEL}" "Reply with the single word: ready" || true

cat <<DONE

==> Done. Verify FROM YOUR LAPTOP (install Tailscale there and log in to the same account):
      curl http://${TS_IP}:11434/api/tags
      python scripts/bench_local_llm.py --url http://${TS_IP}:11434/v1 --model ${FAST_MODEL}
    Then in WISDOM's .env:
      SELF_HOSTED_LLM_URLS=http://127.0.0.1:11434/v1,http://${TS_IP}:11434/v1
      SELF_HOSTED_LLM_FAST=${FAST_MODEL}
      SELF_HOSTED_LLM_SMART=${SMART_MODEL:-${FAST_MODEL}}
DONE
