"""Hardware tests for Go2Adapter on a real Unitree Go2 EDU (Ethernet, 192.168.123.161).

    uv sync --extra unitree_go2
    uv run pytest tests/hardware/test_go2.py -v -m hardware --robot unitree_go2
    (add --interface enp4s0 to name the network interface)

These tests drive the robot: keep it on flat ground with room to move, and the remote's emergency stop at hand.
"""

import time

import pytest

from monorobot.hal.adapters.unitree_go2 import Go2Adapter

GO2_HOST = "192.168.123.161"


def _gentle_reset(go2):
    go2.sit()
    time.sleep(3)


@pytest.fixture(scope="session")
def go2(robot_name, net_interface):
    """One Go2Adapter for the whole session: DDS discovery takes seconds on every connect."""
    if robot_name != "unitree_go2":
        pytest.skip("requires --robot unitree_go2")
    adapter = Go2Adapter(host=GO2_HOST, interface=net_interface or None)
    if not adapter.connect():
        pytest.skip("could not connect to Go2")
    yield adapter
    adapter.disconnect()


@pytest.mark.hardware
def test_go2_connect(go2):
    assert go2.is_connected()
    frame = go2.get_telemetry()
    assert frame.robot == "unitree_go2"
    assert len(frame.joints) == 12

@pytest.mark.hardware
def test_go2_telemetry_data_quality(go2):
    go2.stand()
    time.sleep(2)
    frame = go2.get_telemetry()

    assert any(j != 0.0 for j in frame.joints), "All joints zero while standing"
    assert frame.imu is not None
    assert len(frame.imu) > 0
    assert frame.base_velocity is not None
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_joint_positions(go2):
    go2.stand()
    time.sleep(2)
    joints = go2.get_joint_positions()
    assert len(joints) == 12
    assert any(j != 0.0 for j in joints), "All joints zero while standing"
    _gentle_reset(go2)


@pytest.mark.hardware
def test_go2_stand_sit(go2):
    assert go2.stand() is True
    time.sleep(3)
    assert go2.sit() is True
    time.sleep(3)

@pytest.mark.hardware
def test_go2_walk_forward(go2):
    go2.stand()
    time.sleep(2)
    for _ in range(20):
        go2.move_base(0.3, 0.0, 0.0)
        time.sleep(0.1)
    go2.stop_base()
    time.sleep(1)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_lateral_movement(go2):
    go2.stand()
    time.sleep(2)
    for _ in range(10):
        go2.move_base(0.0, -0.2, 0.0)
        time.sleep(0.1)
    go2.stop_base()
    time.sleep(1)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_rotation(go2):
    go2.stand()
    time.sleep(2)
    for _ in range(10):
        go2.move_base(0.0, 0.0, 0.5)
        time.sleep(0.1)
    go2.stop_base()
    time.sleep(1)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_stop_base(go2):
    go2.stand()
    time.sleep(2)
    go2.move_base(0.3, 0.0, 0.0)
    time.sleep(0.5)
    go2.stop_base()
    time.sleep(1)
    frame = go2.get_telemetry()
    assert frame is not None
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_gait_switch(go2):
    go2.stand()
    time.sleep(2)
    assert go2.set_gait("walk") is True
    time.sleep(1)
    assert go2.set_gait("trot") is True
    time.sleep(1)
    _gentle_reset(go2)

def _walk_for_one_meter(go2, vx: float = 0.3) -> None:
    duration = 1.0 / vx
    steps = int(duration / 0.1)
    for _ in range(steps):
        go2.move_base(vx, 0.0, 0.0)
        time.sleep(0.1)
    go2.stop_base()
    time.sleep(1)

@pytest.mark.hardware
def test_go2_gait_static_walk(go2):
    go2.stand()
    time.sleep(2)
    assert go2.set_gait("walk") is True
    time.sleep(1)
    _walk_for_one_meter(go2)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_gait_trot_run(go2):
    go2.stand()
    time.sleep(2)
    assert go2.set_gait("trot") is True
    time.sleep(1)
    _walk_for_one_meter(go2, vx=0.4)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_gait_free_walk(go2):
    go2.stand()
    time.sleep(2)
    assert go2.set_gait("free") is True
    time.sleep(1)
    _walk_for_one_meter(go2)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_gait_classic_walk(go2):
    go2.stand()
    time.sleep(2)
    assert go2.toggle_trick("classic_walk", True) is True
    time.sleep(1)
    _walk_for_one_meter(go2)
    assert go2.toggle_trick("classic_walk", False) is True
    time.sleep(1)
    _gentle_reset(go2)



@pytest.mark.hardware
def test_go2_pose_toggle(go2):
    go2.stand()
    time.sleep(2)
    assert go2.toggle_trick("pose", True) is True
    time.sleep(2)
    assert go2.toggle_trick("pose", False) is True
    time.sleep(1)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_recover(go2):
    go2.sit()
    time.sleep(2)
    assert go2.recover() is True
    time.sleep(2)
    assert go2.is_connected()
    _gentle_reset(go2)


@pytest.mark.hardware
def test_go2_hello(go2):
    go2.stand()
    time.sleep(2)
    assert go2.trick("hello") is True
    go2.wait_for_action(timeout=10)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_stretch(go2):
    go2.stand()
    time.sleep(2)
    assert go2.trick("stretch") is True
    go2.wait_for_action(timeout=10)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_heart(go2):
    go2.stand()
    time.sleep(2)
    assert go2.trick("heart") is True
    go2.wait_for_action(timeout=10)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_scrape(go2):
    go2.stand()
    time.sleep(2)
    assert go2.trick("scrape") is True
    go2.wait_for_action(timeout=10)
    _gentle_reset(go2)




@pytest.mark.hardware
def test_go2_body_euler(go2):
    go2.stand()
    time.sleep(2)
    assert go2.body_pose(0.0, 0.3, 0.0) is True
    time.sleep(2)
    assert go2.body_pose(0.0, 0.0, 0.0) is True
    time.sleep(1)
    _gentle_reset(go2)






@pytest.mark.hardware
def test_go2_capture_image(go2):
    frame = go2.capture_image()
    if frame is None:
        pytest.skip("VideoClient not available")
    assert frame.shape[2] == 3, "Image should be BGR (3 channels)"
    assert frame.shape[0] > 0 and frame.shape[1] > 0, "Image should have non-zero dimensions"

@pytest.mark.hardware
def test_go2_capture_image_resolution(go2):
    """The front camera reports 1280x720 or 1920x1080, depending on firmware."""
    frame = go2.capture_image()
    if frame is None:
        pytest.skip("VideoClient not available")
    h, w = frame.shape[:2]
    assert w >= 640 and h >= 480, f"Unexpectedly small frame: {w}x{h}"
    aspect = w / h
    assert 1.5 < aspect < 2.0, f"Unexpected aspect ratio {aspect:.2f} ({w}x{h})"

@pytest.mark.hardware
def test_go2_save_image(go2, tmp_path):
    import os
    path = str(tmp_path / "go2_test.jpg")
    result = go2.save_image(path)
    if not result:
        pytest.skip("VideoClient not available or capture failed")
    assert os.path.exists(path), f"Image file not found at {path}"
    assert os.path.getsize(path) > 1000, "Image file too small — likely corrupt"

@pytest.mark.hardware
def test_go2_capture_multiple_frames(go2):
    for i in range(5):
        frame = go2.capture_image()
        if frame is None:
            pytest.skip("VideoClient not available")
        assert frame.shape[2] == 3, f"Frame {i} is not BGR"
        time.sleep(0.2)



@pytest.mark.hardware
def test_go2_dance1(go2):
    go2.stand()
    time.sleep(2)
    assert go2.trick("dance1") is True
    go2.wait_for_action(timeout=60)
    _gentle_reset(go2)

@pytest.mark.hardware
def test_go2_dance2(go2):
    go2.stand()
    time.sleep(2)
    assert go2.trick("dance2") is True
    go2.wait_for_action(timeout=60)
    _gentle_reset(go2)

# Keep this test last.
@pytest.mark.hardware
def test_go2_emergency_stop(go2):
    go2.stand()
    time.sleep(2)
    go2.emergency_stop()
    # The dog stops walking and stays standing; it damps only if it had not stopped. Verify visually.
    time.sleep(2)
