#!/usr/bin/env bash
# One-command setup for Unitree Go2 development.
#
# What it does:
#   1. Installs system build dependencies (cmake, gcc, g++)
#   2. Clones and builds CycloneDDS 0.10.x from source
#   3. Sets CYCLONEDDS_HOME so the Python bindings can find it
#   4. Runs uv sync --extra unitree_go2 --extra dev
#
# Usage:
#   chmod +x scripts/setup_go2.sh
#   ./scripts/setup_go2.sh
#
# Prerequisites:
#   - Linux (x86_64 or aarch64) — CycloneDDS does not build on macOS
#   - uv installed (curl -LsSf https://astral.sh/uv/install.sh | sh)
#   - sudo access (for apt-get)
#
# After running:
#   - CYCLONEDDS_HOME is appended to ~/.bashrc (persists across sessions)
#   - You can run: uv run pytest tests/hardware/test_go2.py -v -m hardware --robot unitree_go2
set -euo pipefail

CYAN='\033[0;36m'
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

info()  { echo -e "${CYAN}[setup_go2]${NC} $*"; }
ok()    { echo -e "${GREEN}[setup_go2]${NC} $*"; }
fail()  { echo -e "${RED}[setup_go2]${NC} $*"; exit 1; }

if [[ "$(uname -s)" != "Linux" ]]; then
    fail "This script only works on Linux. CycloneDDS CRC library requires Linux (x86_64 or aarch64)."
fi

info "Installing build dependencies (cmake, gcc, g++)..."
sudo apt-get update -qq
sudo apt-get install -y -qq cmake gcc g++ git > /dev/null 2>&1
ok "Build dependencies installed"

CYCLONE_DIR="$HOME/cyclonedds"
CYCLONE_INSTALL="$CYCLONE_DIR/install"

if [[ -d "$CYCLONE_INSTALL/lib" ]]; then
    info "CycloneDDS already built at $CYCLONE_INSTALL — skipping build"
else
    info "Cloning CycloneDDS 0.10.x..."
    rm -rf "$CYCLONE_DIR"
    git clone --quiet --depth 1 -b releases/0.10.x \
        https://github.com/eclipse-cyclonedds/cyclonedds.git "$CYCLONE_DIR"

    info "Building CycloneDDS (this takes ~1 minute)..."
    mkdir -p "$CYCLONE_DIR/build"
    cd "$CYCLONE_DIR/build"
    cmake .. -DCMAKE_INSTALL_PREFIX="$CYCLONE_INSTALL" > /dev/null 2>&1
    cmake --build . --target install -j"$(nproc)" > /dev/null 2>&1
    cd - > /dev/null

    ok "CycloneDDS built at $CYCLONE_INSTALL"
fi

export CYCLONEDDS_HOME="$CYCLONE_INSTALL"

if ! grep -q "CYCLONEDDS_HOME" "$HOME/.bashrc" 2>/dev/null; then
    echo "" >> "$HOME/.bashrc"
    echo "# CycloneDDS for Unitree Go2 SDK (added by setup_go2.sh)" >> "$HOME/.bashrc"
    echo "export CYCLONEDDS_HOME=$CYCLONE_INSTALL" >> "$HOME/.bashrc"
    ok "CYCLONEDDS_HOME added to ~/.bashrc"
else
    info "CYCLONEDDS_HOME already in ~/.bashrc"
fi

# The script may be called from any directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

info "Running uv sync --extra unitree_go2 --extra dev..."
cd "$REPO_ROOT"
uv sync --extra unitree_go2 --extra dev

ok "Setup complete!"
echo ""
echo "  Next steps:"
echo "    1. Connect your Go2 EDU via Ethernet"
echo "    2. Set your laptop IP to 192.168.123.x (same subnet as robot)"
echo "    3. Find your Ethernet interface:  ip link"
echo "    4. Run the hardware tests:"
echo "       uv run pytest tests/hardware/test_go2.py -v -m hardware --robot unitree_go2"
echo ""
