#!/usr/bin/env python3
"""Inspect Linux CAN interfaces and their USB identities for a YAM arm pair.

Run ``python scripts/diagnose_yam_ports.py`` (or add ``--json``).
Uses only sysfs reads and ``ip -json -details -statistics link show``.
Does not open CAN sockets, send frames, configure interfaces or connect an SDK.
USB identity identifies the CAN adapter; it does not establish the arm's role.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ARPHRD_CAN = "280"  # sysfs `type` value of CAN interfaces (linux/if_arp.h)
IP_COMMAND = ["ip", "-json", "-details", "-statistics", "link", "show"]

def can_state_note(state: str | None) -> str:
    """Explain controller state without mistaking ERROR-ACTIVE for a fault."""
    notes = {
        "ERROR-ACTIVE": "Normal CAN error-handling state; does not prove an arm is responding.",
        "ERROR-WARNING": "CAN error counters have reached the warning threshold.",
        "ERROR-PASSIVE": "CAN error counters are elevated; controller is error-passive.",
        "BUS-OFF": "CAN bus fault: controller has stopped participating on the bus.",
        "STOPPED": "CAN controller is stopped.",
        "SLEEPING": "CAN controller is sleeping.",
    }
    return notes.get(state or "", "CAN controller state is unavailable or unrecognized.")

def parse_ip_links(payload: str) -> dict[str, dict[str, Any]]:
    links = json.loads(payload)
    if not isinstance(links, list) or any(not isinstance(link, dict) for link in links):
        raise ValueError("expected a JSON array of link objects from ip")

    result = {}
    for link in links:
        info = link.get("linkinfo") or {}
        if link.get("link_type") != "can" and info.get("info_kind") not in {"can", "vcan"}:
            continue
        name = link.get("ifname")
        if not isinstance(name, str) or not name:
            raise ValueError("CAN link from ip has no interface name")
        data = info.get("info_data") or {}
        timing = data.get("bittiming") or {}
        stats = link.get("stats64") or link.get("stats") or {}
        rx, tx = stats.get("rx") or {}, stats.get("tx") or {}
        result[name] = {
            "kind": info.get("info_kind", "can"),
            "admin_state": "UP" if "UP" in (link.get("flags") or []) else "DOWN",
            "operstate": link.get("operstate"),
            "can_state": data.get("state"),
            "bitrate": timing.get("bitrate", data.get("bitrate")),
            "rx_packets": rx.get("packets"),
            "tx_packets": tx.get("packets"),
            "rx_errors": rx.get("errors"),
            "tx_errors": tx.get("errors"),
        }
    return result

def read_ip_links() -> tuple[dict[str, dict[str, Any]], str | None]:
    try:
        proc = subprocess.run(IP_COMMAND, capture_output=True, text=True, timeout=5, check=False)
    except FileNotFoundError:
        return {}, "ip command not found; install iproute2 to report CAN state and bitrate."
    except subprocess.TimeoutExpired:
        return {}, "ip link inspection timed out after 5 seconds."
    except OSError as exc:
        return {}, f"Cannot run ip link inspection: {exc}"
    if proc.returncode:
        detail = proc.stderr.strip() or proc.stdout.strip() or "no error text"
        return {}, f"ip link inspection failed (exit {proc.returncode}): {detail}"
    try:
        return parse_ip_links(proc.stdout), None
    except (ValueError, TypeError, AttributeError) as exc:
        return {}, f"Cannot parse ip link JSON: {exc}"

def _read_text(path: Path, errors: list[str]) -> str | None:
    try:
        return path.read_text().strip() or None
    except FileNotFoundError:
        return None
    except OSError as exc:
        errors.append(f"Cannot read {path}: {exc}")
        return None

def find_usb_identity(net_path: Path, errors: list[str]) -> dict[str, Any] | None:
    """Find the nearest USB device ancestor, avoiding the upstream hub's identity."""
    try:
        resolved = net_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        errors.append(f"Cannot resolve sysfs interface {net_path}: {exc}")
        return None
    for parent in resolved.parents:
        vendor = _read_text(parent / "idVendor", errors)
        product = _read_text(parent / "idProduct", errors)
        if vendor is None and product is None:
            continue
        return {
            "path": parent.name,
            "sysfs_path": str(parent),
            "vendor_id": vendor,
            "product_id": product,
            "manufacturer": _read_text(parent / "manufacturer", errors),
            "product": _read_text(parent / "product", errors),
            "serial": _read_text(parent / "serial", errors),
        }
    return None

def collect_diagnostics(sysfs_root: Path = Path("/sys/class/net")) -> dict[str, Any]:
    links, ip_error = read_ip_links()
    errors = [ip_error] if ip_error else []
    try:
        paths = {
            path.name: path for path in sysfs_root.iterdir()
            if _read_text(path / "type", errors) == ARPHRD_CAN
        }
    except OSError as exc:
        paths = {}
        errors.append(f"Cannot enumerate CAN interfaces under {sysfs_root}: {exc}")

    interfaces = []
    for name in sorted(paths.keys() | links.keys()):
        path = paths.get(name)
        details = dict(links.get(name, {}))
        row = {
            "name": name,
            "kind": "can",
            "admin_state": None,
            "operstate": None,
            "can_state": None,
            "bitrate": None,
            "rx_packets": None,
            "tx_packets": None,
            "rx_errors": None,
            "tx_errors": None,
            **details,
            "sysfs_path": str(path.resolve()) if path else None,
            "usb": find_usb_identity(path, errors) if path else None,
        }
        if path:
            if row["operstate"] is None:
                row["operstate"] = _read_text(path / "operstate", errors)
            if row["admin_state"] is None:
                flags = _read_text(path / "flags", errors)
                if flags is not None:
                    try:
                        row["admin_state"] = "UP" if int(flags, 0) & 1 else "DOWN"
                    except ValueError:
                        errors.append(f"Invalid interface flags for {name}: {flags!r}")
            for key in ("rx_packets", "tx_packets", "rx_errors", "tx_errors"):
                if row[key] is None:
                    value = _read_text(path / "statistics" / key, errors)
                    if value is not None:
                        try:
                            row[key] = int(value)
                        except ValueError:
                            errors.append(f"Invalid {key} counter for {name}: {value!r}")
        row["can_state_note"] = can_state_note(row["can_state"])
        interfaces.append(row)
    return {"interfaces": interfaces, "errors": errors}

def print_report(report: dict[str, Any]) -> None:
    print("YAM CAN/USB inspection (read-only)")
    for row in report["interfaces"]:
        print(f"\n{row['name']} ({row['kind']})")
        print(f"  Interface: {row['admin_state'] or 'unknown'}; "
              f"operstate: {row['operstate'] or 'unknown'}")
        print(f"  CAN state: {row['can_state'] or 'unknown'} — {row['can_state_note']}")
        bitrate = row["bitrate"]
        print(f"  Bitrate: {str(bitrate) + ' bit/s' if bitrate is not None else 'unknown'}")
        for direction in ("rx", "tx"):
            packets, errors = row[f"{direction}_packets"], row[f"{direction}_errors"]
            print(f"  {direction.upper()}: "
                  f"{packets if packets is not None else 'unknown'} packets; "
                  f"{errors if errors is not None else 'unknown'} errors")
        usb = row["usb"]
        if usb:
            print(f"  USB path: {usb['path']}; "
                  f"ID: {usb['vendor_id'] or '?'}:{usb['product_id'] or '?'}")
            print(f"  USB device: {usb['manufacturer'] or 'unknown manufacturer'} / "
                  f"{usb['product'] or 'unknown product'}")
            print(f"  USB serial: {usb['serial'] or 'not reported'}")
            print(f"  USB sysfs: {usb['sysfs_path']}")
        else:
            print("  USB identity: unavailable (may be a non-USB or virtual CAN interface)")
    if not report["interfaces"]:
        print("\nNo CAN interfaces found in the available metadata.")
    print("\nUSB identities do not establish leader/follower roles. "
          "Packet counts are cumulative; zero traffic does not confirm arm connectivity.")
    for error in report["errors"]:
        print(f"ERROR: {error}", file=sys.stderr)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print structured diagnostic results")
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        report = {
            "interfaces": [],
            "errors": ["This diagnostic requires Linux sysfs and SocketCAN."],
        }
    else:
        report = collect_diagnostics()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return 1 if report["errors"] else 0

if __name__ == "__main__":
    raise SystemExit(main())
