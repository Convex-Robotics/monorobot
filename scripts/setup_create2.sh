#!/usr/bin/env bash
# One-command setup for iRobot Create 2 development.
#
# What it does:
#   1. Adds the current user to the 'dialout' group (serial port access)
#   2. Sets up USB access for the robots' boards (scripts/linux/setup-usb-access.sh: mode 0660 for
#      the seat and dialout, never 0666)
#   3. Lists the FTDI cables plugged in by their /dev/serial/by-id/ names: the Create 2's port is
#      its cable's by-id name, which carries the cable's serial number. No /dev/create2 link: a rule
#      by USB ids (0403:6001, 0403:6015) also matches the AL5D's SSC-32U and any FTDI cable
#   4. Runs uv sync --extra irobot_create2 --extra dev
#
# Usage:
#   chmod +x scripts/setup_create2.sh
#   ./scripts/setup_create2.sh
#
# Prerequisites:
#   - Linux (tested on Ubuntu 22.04+)
#   - uv installed (curl -LsSf https://astral.sh/uv/install.sh | sh)
#   - sudo access (for the USB access rule + group membership)
#   - USB FTDI cable (e.g. EZSync018, Adafruit 2438) plugged in
#
# After running:
#   - Log out and back in (or reboot) for the dialout group to take effect
#   - Plug in the Create 2's cable and find its name: ls -l /dev/serial/by-id/
#   - Run: CREATE2_PORT='/dev/serial/by-id/usb-FTDI_<cable>-if00-port0' \
#       uv run pytest tests/hardware/test_create2.py -v -m hardware --robot irobot_create2
set -euo pipefail

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

info()  { echo -e "${CYAN}[setup_create2]${NC} $*"; }
ok()    { echo -e "${GREEN}[setup_create2]${NC} $*"; }
warn()  { echo -e "${YELLOW}[setup_create2]${NC} $*"; }
fail()  { echo -e "${RED}[setup_create2]${NC} $*"; exit 1; }

if [[ "$(uname -s)" != "Linux" ]]; then
    fail "This script only works on Linux."
fi

NEEDS_LOGOUT=false

info "Checking serial port permissions..."
if id -nG "$USER" | grep -qw dialout; then
    ok "User '$USER' is already in the 'dialout' group"
else
    info "Adding '$USER' to the 'dialout' group..."
    sudo usermod -aG dialout "$USER"
    ok "User '$USER' added to 'dialout' group"
    NEEDS_LOGOUT=true
fi

info "Setting up USB access for the robots' boards..."
sudo bash "$(dirname "$0")/linux/setup-usb-access.sh"

# An earlier copy of this script linked /dev/create2 to every FTDI cable by its USB ids (0403:6001 and
# 0403:6015), which the AL5D's SSC-32U and generic FTDI cables share: the link could point at another
# device. Name that rule and the line that removes it; never remove it unasked.
OLD_RULE_FILE="/etc/udev/rules.d/99-create2.rules"
if [[ -f "$OLD_RULE_FILE" ]]; then
    warn "$OLD_RULE_FILE (from an earlier run of this script) links /dev/create2 to any FTDI cable,"
    warn "the AL5D's included. Don't use /dev/create2. Remove the rule with:"
    warn "  sudo rm $OLD_RULE_FILE && sudo udevadm control --reload-rules"
    warn "then unplug the cable and plug it in again: a /dev/create2 link already made stays until then."
fi

# The cable's port, by name: each FTDI cable's /dev/serial/by-id/ name carries its serial number, so it
# names that one cable. The AL5D's SSC-32U is an FTDI chip too: the Create 2's cable is the name that
# appears when it is plugged in. Nothing here opens a port.
shopt -s nullglob
CABLES=(/dev/serial/by-id/*FTDI*)
shopt -u nullglob
if [[ ${#CABLES[@]} -eq 0 ]]; then
    warn "No name under /dev/serial/by-id/ says FTDI (a clone or vendor-branded cable may not)."
    warn "Plug in the Create 2's cable, then find its name with: ls -l /dev/serial/by-id/"
else
    info "FTDI cables plugged in now (the Create 2's is the one that appears when you plug its cable in):"
    for cable in "${CABLES[@]}"; do
        info "  $cable"
    done
fi

# The script may be called from any directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

info "Running uv sync --extra irobot_create2 --extra dev..."
cd "$REPO_ROOT"
uv sync --extra irobot_create2 --extra dev

ok "Setup complete!"
echo ""
if [[ "$NEEDS_LOGOUT" == true ]]; then
    echo -e "  ${YELLOW}⚠ You must log out and back in (or reboot) for the dialout group to take effect.${NC}"
    echo ""
fi
echo "  Next steps:"
echo "    1. Connect the Create 2 via the mini-DIN → USB FTDI cable"
echo "    2. Press the power button on the robot to wake it up"
echo "    3. Find the cable's name (the one that appears when you plug it in; never guess /dev/ttyUSB0):"
echo "       ls -l /dev/serial/by-id/"
echo "    4. Run the hardware tests with that name:"
echo "       CREATE2_PORT='/dev/serial/by-id/usb-FTDI_<cable>-if00-port0' PYTHONPATH= \\"
echo "         uv run pytest tests/hardware/test_create2.py -v -m hardware --robot irobot_create2"
echo ""
