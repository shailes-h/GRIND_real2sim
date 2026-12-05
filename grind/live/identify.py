"""Stage 1 of a live setup: find the robot hardware on this PC and name every part of it.

    .venv-live/bin/python -m grind.live.identify --out runs/live/rig

Finds every SocketCAN interface that is up, checks that each carries a YAM arm (7 motors, read-only
register survey), every RealSense camera and every USB-serial port.  Then, one arm at a time, it lifts
the tool about 5 cm up and forward, holds, and returns to the start pose: the side of the top-camera image
that changed names the arm left or right, and the wrist camera whose image changed most is that arm's.
Last, the operator moves the left STAR leader and then the right one; the order the serial ports moved in
names them.  Writes rig.json (CAN interface -> side and wrist camera serial; top camera serial; leader USB
ports, which survive replugs where ttyUSB numbers do not) and the before/after images it decided from.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LIFT = np.array([0.03, 0.0, 0.05])  # m, tool motion in the arm base frame: forward, up
MAX_STEP = 0.5                       # rad, largest joint change allowed for the lift
MOVE_S = 3.0                         # s, each way
RATE = 100                           # Hz


def can_interfaces() -> list[str]:
    links = json.loads(subprocess.check_output(["ip", "-j", "link", "show", "type", "can"]))
    return [link["ifname"] for link in links if "UP" in link.get("flags", [])]


def serial_ports() -> list[str]:
    return sorted(str(p) for p in Path("/dev").glob("ttyUSB*")) + sorted(str(p) for p in Path("/dev").glob("ttyACM*"))


def usb_port(tty: str, sys_class: Path = Path("/sys/class/tty")) -> str:
    """Physical USB port of a serial device ("1-3" for a device on port 3 of bus 1): stable across replugs
    and reboots as long as the cable stays in the same socket, unlike ttyUSB numbering."""
    device = (sys_class / Path(tty).name / "device").resolve()      # .../usb1/1-3/1-3:1.0/ttyUSB0
    interface = next(p for p in (device, *device.parents) if ":" in p.name)
    return interface.name.split(":")[0]


def tty_on_port(port: str, sys_class: Path = Path("/sys/class/tty")) -> str:
    """The /dev path of the serial device on a USB port (inverse of `usb_port`)."""
    for tty in sorted(sys_class.glob("ttyUSB*")) + sorted(sys_class.glob("ttyACM*")):
        if usb_port(tty.name, sys_class) == port:
            return f"/dev/{tty.name}"
    raise LookupError(f"no serial device on USB port {port}")


class FirstMovers:
    """Order in which sources moved: a source counts once, when any of its values first differs from its first
    sample by more than `threshold`."""

    def __init__(self, threshold: float = 20.0):
        self.threshold, self.reference, self.order = threshold, {}, []

    def add(self, source: str, values) -> bool:
        """Take one sample; True if it is the one that made `source` count as moved."""
        values = np.asarray(values, float)
        first = self.reference.setdefault(source, values)
        if source in self.order or np.abs(values - first).max() <= self.threshold:
            return False
        self.order.append(source)
        return True


def star_samples(ports: list[str], timeout_s: float):
    """Joint readings of STAR leaders on `ports`, round robin, until `timeout_s`. Read-only: never moves them."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/lerobot/src/lerobot/teleoperators/bi_stararm_leader"))
    import stararm_bus
    readers = {port: stararm_bus.StarArmReader(port) for port in ports}
    for reader in readers.values():
        reader.connect()
    try:
        end = time.time() + timeout_s
        while time.time() < end:
            for port, reader in readers.items():
                try:
                    yield port, list(reader.read().values())
                except RuntimeError:        # a dropped reply; the next read is a few ms away
                    continue
    finally:
        for reader in readers.values():
            reader.disconnect()


def pair_leaders(ports: list[str], timeout_s: float = 120.0) -> dict[str, str]:
    """Ask the operator to move the left leader, then the right; name their USB ports by the order they moved."""
    print(f"\nMove the LEFT leader clearly, then the RIGHT one (within {timeout_s:.0f} s).", flush=True)
    movers = FirstMovers()
    stream = star_samples(ports, timeout_s)
    for port, values in stream:
        if movers.add(port, values):
            print(f"  {port} moved", flush=True)
            if len(movers.order) == len(ports):
                stream.close()
                break
    assert len(movers.order) == 2, f"expected two leaders to move, saw {movers.order}"
    return dict(left=usb_port(movers.order[0]), right=usb_port(movers.order[1]))


class Cameras:
    """Every RealSense on the bus, colour and depth at the 640x480 the recordings use."""

    def __init__(self):
        import pyrealsense2 as rs
        self.pipes, self.models = {}, {}
        for device in rs.context().query_devices():
            serial, name = device.get_info(rs.camera_info.serial_number), device.get_info(rs.camera_info.name)
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            pipe = rs.pipeline()
            pipe.start(config)
            self.pipes[serial], self.models[serial] = pipe, name
        for _ in range(30):     # let auto exposure settle
            self.grab()

    def intrinsics(self) -> dict[str, dict]:
        """Factory intrinsics of every camera at the 640x480 the recordings use: colour (top level), depth (`depth`),
        the depth scale and the depth-to-colour transform.  Recorded depth images are not aligned to colour."""
        import pyrealsense2 as rs

        def lens(stream):
            i = stream.as_video_stream_profile().get_intrinsics()
            return dict(width=i.width, height=i.height, fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy, model=str(i.model),
                        coeffs=list(i.coeffs))

        out = {}
        for serial, pipe in self.pipes.items():
            profile = pipe.get_active_profile()
            color, depth = profile.get_stream(rs.stream.color), profile.get_stream(rs.stream.depth)
            e = depth.get_extrinsics_to(color)
            T = np.eye(4)
            T[:3, :3] = np.array(e.rotation).reshape(3, 3).T        # librealsense stores it column-major
            T[:3, 3] = e.translation
            out[serial] = dict(**lens(color), depth=lens(depth), depth_to_color=T.round(6).tolist(),
                               depth_scale_m=profile.get_device().first_depth_sensor().get_depth_scale())
        return out

    def grab(self) -> dict[str, np.ndarray]:
        return {s: np.asanyarray(p.wait_for_frames().get_color_frame().get_data()).copy() for s, p in self.pipes.items()}

    def top(self) -> str:
        found = [s for s, n in self.models.items() if "D435" in n]
        assert len(found) == 1, f"expected one D435 as top camera, found {self.models}"
        return found[0]

    def close(self):
        for p in self.pipes.values():
            p.stop()


def change(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel change mask between two colour images."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return d > 40


def lift_target(kinematics, q: np.ndarray) -> np.ndarray:
    """Joint positions that move the tool by LIFT, solved by damped least squares on the first three joints."""
    def tool(q6):
        return kinematics.fk(np.concatenate([q6, np.zeros(kinematics._configuration.model.nq - 6)]))[:3, 3]

    target = tool(q) + LIFT
    x = q.copy()
    for _ in range(50):
        err = target - tool(x)
        if np.linalg.norm(err) < 1e-3:
            break
        J = np.zeros((3, 3))
        for j in range(3):
            dx = x.copy()
            dx[j] += 1e-4
            J[:, j] = (tool(dx) - tool(x)) / 1e-4
        x[:3] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)
    step = x - q
    assert np.abs(step).max() <= MAX_STEP, f"lift needs {np.round(step, 3)} rad, more than {MAX_STEP}"
    return x


def move(robot, a: np.ndarray, b: np.ndarray):
    n = int(MOVE_S * RATE)
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)
        robot.command_joint_pos(a + s * (b - a))
        time.sleep(1 / RATE)


def probe(channel: str, cameras: Cameras, out: Path) -> dict:
    """Lift one arm, look, put it back. Returns the image changes it caused."""
    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.robots.kinematics import Kinematics
    from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

    kinematics = Kinematics(combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310), "grasp_site")
    robot = get_yam_robot(channel=channel, zero_gravity_mode=False)    # holds where it is
    try:
        start = np.array(robot.get_joint_pos(), float)
        target = start.copy()
        target[:6] = lift_target(kinematics, start[:6])
        print(f"{channel}: start {np.round(start, 3)}, lift step {np.round(target - start, 3)}", flush=True)
        time.sleep(0.5)
        before = cameras.grab()
        move(robot, start, target)
        time.sleep(1.0)
        after = cameras.grab()
        reached = np.array(robot.get_joint_pos(), float)
        move(robot, reached, start)
        time.sleep(1.0)
    finally:
        robot.close()
    import imageio.v3 as iio
    changed = {}
    for serial in before:
        mask = change(before[serial], after[serial])
        changed[serial] = mask
        iio.imwrite(out / f"{channel}_{serial}.jpg", np.concatenate([before[serial], after[serial]], axis=1))
    return dict(changed=changed, tracking_error=float(np.abs(reached - target)[:6].max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="find and survey only, move nothing")
    parser.add_argument("--refresh-intrinsics", action="store_true", help="only rewrite the camera intrinsics of rig.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.refresh_intrinsics:
        rig = json.loads((args.out / "rig.json").read_text())
        cameras = Cameras()
        rig["intrinsics"] = cameras.intrinsics()
        cameras.close()
        (args.out / "rig.json").write_text(json.dumps(rig, indent=1))
        return

    channels = can_interfaces()
    print("CAN up:", channels)
    arms = []
    for channel in channels:
        survey = subprocess.run([sys.executable, "-m", "i2rt.motor_drivers.dm_driver", "--channel", channel, "--motor-id",
                                 *"1234567", "--survey-only", "--check-motor-types"], capture_output=True, text=True, timeout=60)
        ok = "motor type check passed" in survey.stderr + survey.stdout
        print(f"{channel}: YAM survey {'passed' if ok else 'FAILED'}")
        if ok:
            arms.append(channel)
    ports = serial_ports()
    cameras = Cameras()
    top = cameras.top()
    print("cameras:", cameras.models, "top:", top, "serial ports:", ports)
    rig = dict(top_camera=top, cameras=cameras.models, intrinsics=cameras.intrinsics(), serial_ports={p: usb_port(p) for p in ports}, arms={})
    if args.dry_run:
        cameras.close()
        print(json.dumps(rig, indent=1))
        return
    try:
        for channel in arms:
            result = probe(channel, cameras, args.out)
            top_mask = result["changed"][top]
            ys, xs = np.nonzero(top_mask)
            assert len(xs) > 200, f"{channel}: top camera saw no motion"
            centre = xs.mean() / top_mask.shape[1]
            wrist_change = {s: m.mean() for s, m in result["changed"].items() if s != top}
            wrist = max(wrist_change, key=wrist_change.get)
            side = "left" if centre < 0.5 else "right"
            print(f"{channel}: motion centred at {centre:.2f} of the top image -> {side}; wrist camera {wrist} "
                  f"(changed {wrist_change}); tracking error {result['tracking_error']:.3f} rad")
            rig["arms"][channel] = dict(side=side, top_image_centre=round(float(centre), 3), wrist_camera=wrist,
                                        wrist_change={s: round(float(v), 3) for s, v in wrist_change.items()})
    finally:
        cameras.close()
    sides = [a["side"] for a in rig["arms"].values()]
    wrists = [a["wrist_camera"] for a in rig["arms"].values()]
    rig["consistent"] = len(set(sides)) == len(sides) and len(set(wrists)) == len(wrists)
    if len(ports) == 2:
        rig["leader_usb_ports"] = pair_leaders(ports)
    (args.out / "rig.json").write_text(json.dumps(rig, indent=1))
    print(json.dumps(rig, indent=1))


if __name__ == "__main__":
    main()
