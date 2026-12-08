"""DeviceProxy.close() asks the device to disconnect before stopping its process."""

from __future__ import annotations

import pytest

from monorobot.hal.device_proxy import DeviceProxy
from monorobot.hal.device_supervisor import DeviceEndpoints
from monorobot.hal.proxy import ProxyClosed
from tests.unit.proxy_fakes import _FakeSupervisor, _OneCallAtATime

pytestmark = pytest.mark.timeout(30)

def _device_proxy(server: _OneCallAtATime) -> DeviceProxy:
    return DeviceProxy(
        supervisor=_FakeSupervisor(server.events),
        endpoints=DeviceEndpoints(cmd=server.endpoints.cmd, notify="none", shm_spec=None),
        device_class_name="ProbeCamera",
        device_role_name="cam",
        device_kind="camera",
    )

def test_close_disconnects_the_device_before_stopping_its_process():
    server = _OneCallAtATime(disconnect_s=0.3)
    proxy = _device_proxy(server)
    try:
        proxy.close()
        assert server.events == ["disconnected", "stopped"]
    finally:
        server.close()

def test_calls_after_close_are_refused():
    server = _OneCallAtATime()
    proxy = _device_proxy(server)
    try:
        proxy.close()
        with pytest.raises(ProxyClosed):
            proxy._rpc("get_frame")
    finally:
        server.close()
