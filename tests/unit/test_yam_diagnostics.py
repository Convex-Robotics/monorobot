"""CAN metadata diagnostics use recorded JSON and synthetic sysfs, never hardware."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts import diagnose_yam_ports as diagnostics


def _usb_interface(root: Path, name: str, usb_path: str, serial: str | None) -> Path:
    hub = root / "devices" / "usb3"
    hub.mkdir(parents=True, exist_ok=True)
    (hub / "idVendor").write_text("1d6b\n")
    (hub / "idProduct").write_text("0002\n")
    (hub / "serial").write_text("upstream-hub\n")
    device = hub / usb_path
    device.mkdir()
    for filename, value in {"idVendor": "1d50", "idProduct": "606f", "product": "USB CAN"}.items():
        (device / filename).write_text(value + "\n")
    if serial is not None:
        (device / "serial").write_text(serial + "\n")
    interface = device / f"{usb_path}:1.0" / "net" / name
    interface.mkdir(parents=True)
    (interface / "type").write_text("280\n")
    (interface / "flags").write_text("0x41\n")
    (interface / "operstate").write_text("unknown\n")
    stats = interface / "statistics"
    stats.mkdir()
    for counter in ("rx_packets", "tx_packets", "rx_errors", "tx_errors"):
        (stats / counter).write_text("0\n")
    net_root = root / "class" / "net"
    net_root.mkdir(parents=True, exist_ok=True)
    link = net_root / name
    link.symlink_to(interface, target_is_directory=True)
    return link

def test_parse_can_bitrate_and_zero_counters_without_false_fault():
    payload = json.dumps([
        {"ifname": "eth0", "link_type": "ether"},
        {
            "ifname": "can0", "link_type": "can", "flags": ["UP", "LOWER_UP"],
            "operstate": "UNKNOWN",
            "linkinfo": {"info_kind": "can", "info_data": {
                "state": "ERROR-ACTIVE", "bittiming": {"bitrate": 1000000},
            }},
            "stats64": {"rx": {"packets": 0, "errors": 0}, "tx": {"packets": 0, "errors": 0}},
        },
    ])
    rows = diagnostics.parse_ip_links(payload)
    assert list(rows) == ["can0"]
    assert rows["can0"]["bitrate"] == 1000000
    assert rows["can0"]["admin_state"] == "UP"
    assert rows["can0"]["rx_packets"] == rows["can0"]["tx_packets"] == 0
    assert diagnostics.can_state_note(rows["can0"]["can_state"]).startswith("Normal CAN")
    assert "fault" in diagnostics.can_state_note("BUS-OFF")

def test_virtual_can_has_no_invented_bitrate_or_controller_state():
    rows = diagnostics.parse_ip_links('[{"ifname":"vcan0","linkinfo":{"info_kind":"vcan"}}]')
    assert rows["vcan0"]["kind"] == "vcan"
    assert rows["vcan0"]["bitrate"] is None
    assert rows["vcan0"]["can_state"] is None

def test_usb_identity_uses_device_not_upstream_hub(tmp_path):
    path = _usb_interface(tmp_path, "can0", "3-10", "arm-adapter-a")
    errors = []
    identity = diagnostics.find_usb_identity(path, errors)
    assert identity["path"] == "3-10"
    assert identity["serial"] == "arm-adapter-a"
    assert identity["vendor_id"] == "1d50"
    assert identity["product_id"] == "606f"
    assert identity["manufacturer"] is None
    assert not errors

def test_missing_usb_serial_does_not_borrow_hub_serial(tmp_path):
    path = _usb_interface(tmp_path, "can1", "3-7", None)
    identity = diagnostics.find_usb_identity(path, [])
    assert identity["path"] == "3-7"
    assert identity["serial"] is None

def test_non_usb_can_has_no_usb_identity(tmp_path):
    interface = tmp_path / "devices" / "virtual" / "net" / "vcan0"
    interface.mkdir(parents=True)
    assert diagnostics.find_usb_identity(interface, []) is None

def test_sysfs_keeps_two_adapters_distinct_when_netlink_denied(tmp_path, monkeypatch):
    _usb_interface(tmp_path, "can0", "3-10", "adapter-a")
    _usb_interface(tmp_path, "can1", "3-7", "adapter-b")
    # An interface's name alone must not be used to identify it as CAN.
    ethernet = tmp_path / "class" / "net" / "can_named_ethernet"
    ethernet.mkdir()
    (ethernet / "type").write_text("1\n")
    monkeypatch.setattr(
        diagnostics, "read_ip_links", lambda: ({}, "netlink: Operation not permitted"),
    )
    report = diagnostics.collect_diagnostics(tmp_path / "class" / "net")
    assert [row["name"] for row in report["interfaces"]] == ["can0", "can1"]
    assert [row["usb"]["path"] for row in report["interfaces"]] == ["3-10", "3-7"]
    assert [row["usb"]["serial"] for row in report["interfaces"]] == ["adapter-a", "adapter-b"]
    assert all(row["admin_state"] == "UP" for row in report["interfaces"])
    assert all(row["rx_packets"] == row["tx_packets"] == 0 for row in report["interfaces"])
    assert all(row["bitrate"] is None for row in report["interfaces"])
    assert report["errors"] == ["netlink: Operation not permitted"]

@pytest.mark.parametrize("outcome, message", [
    (FileNotFoundError(), "ip command not found"),
    (subprocess.TimeoutExpired("ip", 5), "timed out"),
    (subprocess.CompletedProcess([], 1, "", "Cannot open netlink socket: Operation not permitted"),
     "Operation not permitted"),
    (subprocess.CompletedProcess([], 0, "not json", ""), "Cannot parse ip link JSON"),
    (subprocess.CompletedProcess([], 0, "{}", ""), "expected a JSON array"),
])
def test_ip_tool_errors_preserve_a_clear_reason(monkeypatch, outcome, message):
    def fake_run(argv, **kwargs):
        # This is the complete allowlisted read-only invocation; never link set or CAN I/O.
        assert argv == ["ip", "-json", "-details", "-statistics", "link", "show"]
        assert not kwargs.get("shell", False)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(diagnostics.subprocess, "run", fake_run)
    links, error = diagnostics.read_ip_links()
    assert not links
    assert message in error

def test_cli_json_reports_partial_results_and_failure_status(monkeypatch, capsys):
    report = {"interfaces": [{"name": "can0"}], "errors": ["ip unavailable"]}
    monkeypatch.setattr(diagnostics.sys, "platform", "linux")
    monkeypatch.setattr(diagnostics, "collect_diagnostics", lambda: report)
    assert diagnostics.main(["--json"]) == 1
    assert json.loads(capsys.readouterr().out) == report
