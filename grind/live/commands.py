"""The data-collection commands of a rig, filled in from the rig.json that `grind.live.identify` wrote.

    .venv-lerobot/bin/python -m grind.live.commands runs/live/rig/rig.json --task "put the tin in the pot" --root datasets/tin

Prints the three commands of a ground-truth recording with the lerobot fork in third_party/lerobot, to run in
the same environment: the follower servers, the STAR-teleoperated recording (`grind.live.record`, which keeps
recording through dropped leader replies and late camera frames), and its replay.  The recording keeps everything the stack
can record (see `commands`), since what a later stage needs is not known yet.  Serial
ports are resolved from the leaders' USB ports at the time this runs, since ttyUSB numbers change on replug.
"""
import argparse
import json
import shlex
from pathlib import Path

from grind.live.identify import tty_on_port

RIGHT_PORT, LEFT_PORT = 1234, 1235      # follower server ports, as lerobot's setup_bi_yam_servers starts them
GRIP_FORCE = 50                         # N, i2rt's default.  Passing any force also selects lerobot's server that
                                        # returns the full observation; the plain i2rt server sends joint_pos only,
                                        # which breaks --robot.record_torques


EPISODE_S = 300                         # s; the operator ends an episode early with n + Enter
# Everything the stack can record goes in: joint angles and gripper (observation + action), tool poses
# (absolute and delta), motor torques, and colour + raw millimetre depth from all three cameras.


def by_side(rig: dict) -> dict[str, dict]:
    """side -> dict(can=..., wrist_camera=...)."""
    sides = {arm["side"]: dict(can=can, wrist_camera=arm["wrist_camera"]) for can, arm in rig["arms"].items()}
    assert sorted(sides) == ["left", "right"], f"need one left and one right arm, have {sorted(sides)}"
    return sides


def cameras(rig: dict, sides: dict) -> str:
    stream = '"type": "intelrealsense", "serial_number_or_name": "{}", "width": 640, "height": 480, "fps": 30, "use_depth": true'
    names = dict(left=sides["left"]["wrist_camera"], right=sides["right"]["wrist_camera"], top=rig["top_camera"])
    return "{ " + ", ".join(f"{name}: {{{stream.format(serial)}}}" for name, serial in names.items()) + " }"


def commands(rig: dict, task: str, root: str, leaders: dict[str, str]) -> dict[str, list[str]]:
    """name -> argv of the follower servers, the recording and the replay of its first episode."""
    sides = by_side(rig)
    robot = ["--robot.type=bi_yam_follower", f"--robot.left_arm_port={LEFT_PORT}", f"--robot.right_arm_port={RIGHT_PORT}"]
    dataset = [f"--dataset.repo_id=local/{Path(root).name}", f"--dataset.root={root}"]
    return dict(
        servers=["python", "-m", "lerobot.scripts.setup_bi_yam_servers", "--follower-only",
                 "--right-follower-can", sides["right"]["can"], "--left-follower-can", sides["left"]["can"],
                 "--grip-force", str(GRIP_FORCE)],
        record=["python", "-m", "grind.live.record", *robot, f"--robot.cameras={cameras(rig, sides)}", "--robot.record_eef_pose=true",
                "--robot.record_torques=true", "--teleop.type=bi_stararm_leader", f"--teleop.left_port={leaders['left']}",
                f"--teleop.right_port={leaders['right']}", *dataset, f"--dataset.single_task={task}",
                "--dataset.num_episodes=1", f"--dataset.episode_time_s={EPISODE_S}", "--dataset.push_to_hub=false",
                "--display_data=false"],
        replay=["lerobot-replay-bi-yam", f"--robot.left_arm_port={LEFT_PORT}", f"--robot.right_arm_port={RIGHT_PORT}",
                *dataset, "--dataset.episode=0", "--method=joint"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("rig", type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--root", required=True, help="dataset directory")
    args = parser.parse_args()
    rig = json.loads(args.rig.read_text())
    leaders = {side: tty_on_port(port) for side, port in rig["leader_usb_ports"].items()}
    for name, argv in commands(rig, args.task, args.root, leaders).items():
        print(f"# {name}\n{shlex.join(argv)}\n")


if __name__ == "__main__":
    main()
