#!/usr/bin/env bash
# Moved: USB access is now scripts/linux/setup-usb-access.sh (the robots' USB chips only, never mode 0666).
exec bash "$(dirname "$0")/linux/setup-usb-access.sh" "$@"
