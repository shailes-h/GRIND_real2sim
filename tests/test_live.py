"""Hardware-free parts of the live rig setup (grind.live)."""
import numpy as np
import pytest

from grind.live import commands
from grind.live.identify import FirstMovers, change, tty_on_port, usb_port

RIG = dict(top_camera="T", arms={"can_b": dict(side="right", wrist_camera="R"), "can_a": dict(side="left", wrist_camera="L")},
           leader_usb_ports=dict(left="1-2", right="1-3"))


def test_first_movers_counts_each_source_once_in_order():
    movers = FirstMovers(threshold=20)
    samples = [("a", [0, 0]), ("b", [5, 5]), ("a", [10, -15]), ("b", [5, 30]), ("a", [40, 0]), ("b", [90, 90])]
    moved = [source for source, values in samples if movers.add(source, values)]
    assert moved == ["b", "a"] and movers.order == ["b", "a"]


def test_first_movers_ignores_noise():
    movers = FirstMovers(threshold=20)
    rng = np.random.default_rng(0)
    assert not any(movers.add(s, rng.normal(0, 0.5, 7)) for _ in range(500) for s in "ab")


def test_change_mask():
    a = np.zeros((4, 4, 3), np.uint8)
    b = a.copy()
    b[1, 2] = (0, 200, 0)
    b[3, 3] = (10, 10, 10)
    assert change(a, b).sum() == 1 and change(a, b)[1, 2]


def test_usb_port_follows_the_socket(tmp_path):
    for tty, port in (("ttyUSB0", "1-3"), ("ttyUSB1", "1-2")):
        serial = tmp_path / "devices/usb1" / port / f"{port}:1.0" / tty      # the layout of the ch341 driver
        serial.mkdir(parents=True)
        (tmp_path / "class" / tty).mkdir(parents=True)
        (tmp_path / "class" / tty / "device").symlink_to(serial)
    assert usb_port("/dev/ttyUSB0", tmp_path / "class") == "1-3"
    assert tty_on_port("1-2", tmp_path / "class") == "/dev/ttyUSB1"
    with pytest.raises(LookupError):
        tty_on_port("2-1", tmp_path / "class")


def test_commands_wire_each_side_consistently():
    argv = commands.commands(RIG, "stack", "datasets/stack", dict(left="/dev/ttyUSB1", right="/dev/ttyUSB0"))
    servers = argv["servers"]
    assert servers[servers.index("--left-follower-can") + 1] == "can_a"
    assert servers[servers.index("--right-follower-can") + 1] == "can_b"
    assert "--grip-force" in servers       # selects the server that returns torques
    assert argv["record"][:3] == ["python", "-m", "grind.live.record"]
    record = " ".join(argv["record"])
    assert '{ left: {"type": "intelrealsense", "serial_number_or_name": "L"' in record
    assert 'right: {"type": "intelrealsense", "serial_number_or_name": "R"' in record
    assert '"serial_number_or_name": "T"' in record
    assert "--teleop.left_port=/dev/ttyUSB1" in record and "--teleop.right_port=/dev/ttyUSB0" in record
    assert f"--robot.left_arm_port={commands.LEFT_PORT}" in record and "--robot.record_torques=true" in record
    assert record.count('"use_depth": true') == 3 and "--robot.record_eef_pose=true" in record
    assert "--dataset.root=datasets/stack" in " ".join(argv["replay"])


def test_commands_refuse_a_rig_without_both_sides():
    rig = dict(RIG, arms={"can_a": dict(side="left", wrist_camera="L"), "can_b": dict(side="left", wrist_camera="R")})
    with pytest.raises(AssertionError):
        commands.commands(rig, "t", "d", dict(left="x", right="y"))
