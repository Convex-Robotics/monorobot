#!/usr/bin/env bash
# Pepper setup — installs the qi SDK and verifies connectivity.
#
# Usage:
#   scripts/setup_pepper.sh                    # install + show next steps
#   scripts/setup_pepper.sh 192.168.1.20     # install + check that IP
set -euo pipefail

IP="${1:-}"
cd "$(dirname "$0")/.."

echo "==> Installing qi (LibQi Python bindings)"
# Use 'uv pip install' (additive) instead of 'uv sync --extra softbank_pepper'
# because sync would uninstall extras for other robots (pyserial, etc.).
uv pip install 'qi>=3.1'

echo
echo "==> Verifying qi import"
uv run python -c "import qi; print('qi', getattr(qi, '__version__', '?'), 'OK')"

if [[ -z "$IP" ]]; then
  echo
  echo "Next steps:"
  echo "  1. Find Pepper's IP: press the button behind its head."
  echo "  2. Re-run with:  scripts/setup_pepper.sh <IP>   (to verify connectivity)"
  echo "  3. Or run the demo:  PEPPER_IP=<IP> uv run python scripts/demo_pepper.py"
  exit 0
fi

echo
echo "==> Pinging $IP"
ping -c 2 -W 2 "$IP" >/dev/null && echo "ping OK" || { echo "ping FAILED — check WiFi"; exit 1; }

echo "==> Checking port 9559"
# NAOqi sends no bytes, so even an open port ends in a timeout. This check never aborts;
# the NAOqi session below is the real connectivity test.
timeout 3 bash -c "cat < /dev/tcp/$IP/9559" >/dev/null 2>&1 || true

echo "==> Trying NAOqi session"
uv run python - "$IP" <<'PY'
import sys, qi
ip = sys.argv[1]
s = qi.Session()
s.connect(f"tcp://{ip}:9559")
mem = s.service("ALMemory")
life = s.service("ALAutonomousLife")
batt = mem.getData("Device/SubDeviceList/Battery/Charge/Sensor/Value")
print(f"  battery:          {batt*100:.0f}%")
print(f"  autonomous life:  {life.getState()}  (adapter will disable on connect)")
PY

echo
echo "All good.  Run the demo:  PEPPER_IP=$IP uv run python scripts/demo_pepper.py"
