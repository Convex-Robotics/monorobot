#!/bin/bash
# Robot App Store (Convex Robotics): USB access to the robots' serial boards, on Linux.
#
#   sudo bash setup-usb-access.sh             install the USB access rule, then plug the robot in again
#   sudo bash setup-usb-access.sh --dialout   also add your account to dialout (for SSH-only use; log in again)
#   sudo bash setup-usb-access.sh --remove    take the rule out again
#
# The rule (70-robot-app-store.rules, in /etc/udev/rules.d/) names only the robots' four USB serial
# chips: the SO-101's CH343 (1a86:55d3), the CH340 some SO-101 boards use (1a86:7523), the AL5D's
# FT231X (0403:6015) and the Create 2's FT232R (0403:6001). The account at the seat may open them
# (uaccess), and so may the dialout group (mode 0660). No other account may, and ModemManager
# leaves them alone. The script reloads udev's rules and triggers only USB devices with those ids.
# It changes no group unless asked (--dialout). --remove deletes the file it installed, reloads
# udev and triggers the same ids.
#
# This script carries the rule itself (between the RULE markers below), so it runs on its own.
# scripts/linux/70-robot-app-store.rules and monorobot/detect/access.py hold the same lines
# (tests/unit/test_udev_rule.py checks that).
#
# The .deb installs the same file name in /usr/lib/udev/rules.d/. udev lets this script's copy in
# /etc/udev/rules.d/ override the package's, so take it out (--remove) once the package is installed.
#
# For tests only: RAS_TEST_ROOT names a folder that stands in for / (its etc/udev/rules.d, sys and
# usr/lib/udev/rules.d), and udevadm and usermod come from the caller's PATH. It counts only when
# the script does not run as root; as root it is refused.
set -eu

RULE_NAME=70-robot-app-store.rules
IDS="1a86:55d3 1a86:7523 0403:6015 0403:6001"
MARK="# Robot App Store (Convex Robotics): USB access to the robots' serial boards."

say() { printf '%s\n' "$*"; }
die() { printf 'setup-usb-access: %s\n' "$*" >&2; exit 2; }

rule_text() {
  cat <<'RULE'
# Robot App Store (Convex Robotics): USB access to the robots' serial boards.
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", TAG+="uaccess", GROUP="dialout", MODE="0660", ENV{ID_MM_DEVICE_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", TAG+="uaccess", GROUP="dialout", MODE="0660", ENV{ID_MM_DEVICE_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6015", TAG+="uaccess", GROUP="dialout", MODE="0660", ENV{ID_MM_DEVICE_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", TAG+="uaccess", GROUP="dialout", MODE="0660", ENV{ID_MM_DEVICE_IGNORE}="1"
RULE
}

usage() {
  say "Usage: sudo bash setup-usb-access.sh [--dialout | --remove]"
  say "  (none)     install the USB access rule for the robots' boards, then plug the robot in again"
  say "  --dialout  also add your account to the dialout group (for SSH-only use; log out and back in)"
  say "  --remove   take the rule out again"
}

ACTION=install
DIALOUT=no
for arg in "$@"; do
  case $arg in
    --remove) ACTION=remove ;;
    --dialout) DIALOUT=yes ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[ "$ACTION" = remove ] && [ "$DIALOUT" = yes ] && die "--remove and --dialout don't go together"

# Where it works: the real system as root, or a stand-in folder in a test.
if [ "$(id -u)" -eq 0 ]; then
  [ -z "${RAS_TEST_ROOT:-}" ] || die "RAS_TEST_ROOT is for tests only and is refused as root"
  ROOT=""
  PATH=/usr/sbin:/usr/bin:/sbin:/bin
  export PATH
elif [ -n "${RAS_TEST_ROOT:-}" ]; then
  [ -d "$RAS_TEST_ROOT" ] || die "RAS_TEST_ROOT is not a folder: $RAS_TEST_ROOT"
  ROOT=$RAS_TEST_ROOT
else
  say "This changes udev's rules, so it needs sudo. Run:"
  say "  sudo bash $0${*:+ $*}"
  exit 1
fi
RULES_DIR=$ROOT/etc/udev/rules.d
RULE_FILE=$RULES_DIR/$RULE_NAME
SYSFS=$ROOT/sys

# Trigger only the USB devices with the robots' ids, and what hangs under them (their tty).
trigger_robot_devices() {
  local dev vid pid id n=0
  for dev in "$SYSFS"/bus/usb/devices/*; do
    [ -r "$dev/idVendor" ] && [ -r "$dev/idProduct" ] || continue
    vid=$(cat "$dev/idVendor")
    pid=$(cat "$dev/idProduct")
    for id in $IDS; do
      if [ "$vid:$pid" = "$id" ]; then
        udevadm trigger --action=change --parent-match="$(cd "$dev" && pwd -P)"
        n=$((n + 1))
      fi
    done
  done
  if [ "$n" -eq 0 ]; then
    say "No robot board is plugged in now. Plug one in and it gets the rule."
  else
    say "Applied the rule to $n plugged-in board(s)."
  fi
}

# Another rule that opens one of these chips to every account (mode 0666 or 0777) wins over this one
# when it comes later (99-create2.rules from an old setup_create2.sh, 99-monorobot-usb.rules from the
# old setup-udev.sh). Name it and the line that removes it; never remove it unasked.
open_rules_note() {
  local f found=""
  for f in "$ROOT"/etc/udev/rules.d/*.rules "$ROOT"/usr/lib/udev/rules.d/*.rules "$ROOT"/lib/udev/rules.d/*.rules; do
    [ -f "$f" ] || continue
    [ "$(basename "$f")" = "$RULE_NAME" ] && continue
    if grep -E 'MODE="?0?(666|777)' "$f" | grep -qiE 'idVendor\}=="?(1a86|0403)'; then
      found="$found $f"
    fi
  done
  [ -n "$found" ] || return 0
  say ""
  for f in $found; do
    say "$f gives every account on this computer access to some of these boards (mode 0666)."
    say "That overrides this rule. Remove it with: sudo rm $f && sudo udevadm control --reload-rules"
  done
}

brltty_note() {
  local f
  for f in "$ROOT"/usr/lib/udev/rules.d/*brltty*.rules "$ROOT"/lib/udev/rules.d/*brltty*.rules \
           "$ROOT"/etc/udev/rules.d/*brltty*.rules; do
    [ -f "$f" ] || continue
    if grep -qi '1a86/7523' "$f"; then
      say ""
      say "brltty is installed, and it claims CH340 boards (1a86:7523), which some SO-101 boards use."
      say "An SO-101 on the CH343 (1a86:55d3) is not affected. If yours is a CH340 board, remove it with:"
      say "  sudo apt remove brltty"
      return
    fi
  done
}

case $ACTION in
  install)
    mkdir -p "$RULES_DIR"
    tmp=$(mktemp "$RULES_DIR/.$RULE_NAME.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    rule_text >"$tmp"
    chmod 0644 "$tmp"
    mv -f "$tmp" "$RULE_FILE"
    trap - EXIT
    say "Installed $RULE_FILE."
    udevadm control --reload-rules
    trigger_robot_devices
    if [ -f "$ROOT/usr/lib/udev/rules.d/$RULE_NAME" ] || [ -f "$ROOT/lib/udev/rules.d/$RULE_NAME" ]; then
      say "The Robot App Store package installs this rule too. This copy overrides it; once the package"
      say "is installed you can take this copy out with: sudo bash setup-usb-access.sh --remove"
    fi
    open_rules_note
    brltty_note
    if [ "$DIALOUT" = yes ]; then
      user=${SUDO_USER:-}
      [ -n "$user" ] && [ "$user" != root ] || die "--dialout needs sudo from your own account (SUDO_USER is not set)"
      usermod -aG dialout "$user"
      say "Added $user to the dialout group. Log out and back in for it to count."
    fi
    say "Done. Plug the robot in again."
    ;;
  remove)
    if [ ! -e "$RULE_FILE" ]; then
      say "$RULE_FILE is not there. Nothing to remove."
      exit 0
    fi
    if ! grep -qxF "$MARK" "$RULE_FILE"; then
      die "$RULE_FILE was not written by this script, so it is left as it is"
    fi
    rm -f "$RULE_FILE"
    say "Removed $RULE_FILE."
    udevadm control --reload-rules
    trigger_robot_devices
    say "Done."
    ;;
esac
