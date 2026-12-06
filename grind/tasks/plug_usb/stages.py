"""plug_usb's stages for `grind.rl.loop`: from the recorded episode and scans on disk to an evaluated teacher.

Inputs (made on the rig beforehand; nothing here moves the robot): the GT episode, the rig description
(`grind.live.identify`), the wrist scans of the hub and a top-camera snapshot of the scene as it is now.
"""
from __future__ import annotations

from pathlib import Path

from grind.rl.loop import Stage, json_gate

INPUTS = dict(
    dataset=Path("datasets/live/usb_plug"),
    rig=Path("runs/live/rig/rig.json"),
    scans="runs/live/scan/hub runs/live/scan/hub_left",
    top_now=Path("runs/live/scan/top_now.npz"),
)

SCENE = "{run}/scene/scene.json"
STATES = "{run}/scene/replay/states.npz"
TEACHER = "{run}/teacher"
SUCCESS_TARGET = 0.9           # the teacher is done when the task succeeds this often from its start, full randomisation


def _teacher(p) -> str:
    import json
    return json.loads(p(f"{TEACHER}/train_summary.json").read_text())["checkpoint"]


def _replay_ok(p):
    import json
    s = json.loads(p("{run}/scene/replay/replay.json").read_text())["summary"]
    won = int(s["envs_succeeded"].split("/")[0])          # states.npz comes from the first copy that succeeded
    return won > 0 and p(STATES).exists(), {k: s[k] for k in ("milestones_s", "success_s", "envs_succeeded")}


def _train_ok(p):
    import json
    s = json.loads(p(f"{TEACHER}/train_summary.json").read_text())
    return s["task_success"] >= SUCCESS_TARGET and s["dr_scale"] >= 1.0, \
        {k: s[k] for k in ("stopped", "first_iteration", "last_iteration", "train_s", "task_success", "drill_success", "dr_scale")}


RESOLVE = dict(teacher=_teacher)       # filled in when a stage needs it: the checkpoint training ended with

STAGES = [
    Stage("calibrate", "top camera and right arm base from the episode's depth (arm meshes, ICP)", "harness",
          ["-m", "grind.live.calibrate", "{dataset}", "--rig", "{rig}", "--out", "{run}/rig"],
          outputs=["{run}/rig/calibration.json"],
          gate=json_gate("{run}/rig/calibration.json",
                         lambda c: max(c["fit"]["left"]["rms_mm"], c["fit"]["right"]["rms_mm"]) < 6.0, ("fit",))),
    Stage("measure", "hub pose in the start, end and present top images; wrist camera mounts from the scans", "harness",
          ["-m", "grind.tasks.plug_usb.measure", "--dataset", "{dataset}", "--top-now", "{top_now}", "--scans",
           *INPUTS["scans"].split(), "--rig", "{rig}", "--calibration", "{run}/rig/calibration.json", "--out", "{run}/scene"],
          outputs=["{run}/scene/hub_poses.json"],
          gate=json_gate("{run}/scene/hub_poses.json", lambda h: min(v["ncc"] for v in h.values()) > 0.5,
                         ("gt_initial", "gt_final"))),
    Stage("build", "scene.json: table, hub with ports, cable and plug, robot, cameras, GT trajectory", "harness",
          ["-m", "grind.tasks.plug_usb.build", "--dataset", "{dataset}", "--rig", "{rig}", "--calibration",
           "{run}/rig/calibration.json", "--poses", "{run}/scene/hub_poses.json", "--out", "{run}/scene"],
          outputs=[SCENE]),
    Stage("replay", "the GT episode in simulation, 8 copies; states of a successful one; camera renders", "lab",
          # from 55 s the scripted inserter replaces the teleoperator's search for the port by eye (see env.py)
          ["-m", "grind.rl.replay", "plug_usb", SCENE, "--out", "{run}/scene/replay", "--num-envs", "8", "--states",
           "--video", "--video-every", "3", "--video-scale", "0.5", "--set", "replay_expert_from_s=55"],
          outputs=[STATES, "{run}/scene/replay/replay.json"], gate=_replay_ok),
    Stage("compare", "simulated and real camera views side by side (for a person or the QA agent to look at)", "harness",
          ["-m", "grind.rl.compare", "{run}/scene/replay", "--dataset", "{dataset}", "--rig", "{rig}"],
          outputs=["{run}/scene/replay/side_by_side.mp4"]),
    Stage("check_success", "the success rule on states built to pass it or to fool it", "lab",
          ["-m", "grind.tasks.plug_usb.check_success", SCENE, "--states", STATES]),
    Stage("check_reward", "reward levels on 200k random task states: order, grasp, monotone, steep", "lab",
          ["-m", "grind.tasks.plug_usb.check_reward"]),
    Stage("audit", "reward level and success rule along the ground truth: rises, climbs, success holds", "lab",
          ["-m", "grind.rl.audit", "plug_usb", SCENE, "--demo", STATES, "--out", "{run}/checks/audit.json",
           "--plot", "{run}/checks/audit.png"],
          outputs=["{run}/checks/audit.json"], gate=json_gate("{run}/checks/audit.json", lambda a: a["ok"],
                                                               ("checks", "success_from_s", "dips"))),
    Stage("scan", "difficulty along the ground truth: the replay's own actions from every second, jolted", "lab",
          ["-m", "grind.rl.scan", "plug_usb", SCENE, "--demo", STATES, "--out", "{run}/checks/difficulty.json",
           "--plot", "{run}/checks/difficulty.png", "--num-envs", "2048"],
          outputs=["{run}/checks/difficulty.json"],
          gate=json_gate("{run}/checks/difficulty.json", lambda d: d["ok"], ("late_success", "replay_success_s", "hard_sections"))),
    Stage("train", "teacher PPO, 16384 copies: prior fading, drills where it fails, hub randomisation widening", "lab",
          ["-m", "grind.rl.train", "plug_usb", SCENE, "--demo", STATES, "--out", TEACHER, "--num-envs", "16384",
           "--steps", "24", "--prior", "--prior-hold", "200", "--prior-decay", "600", "--drill", "0.5",
           "--init-std", "0.05", "--gripper-std", "0.2", "--history", "3", "--dr-start", "0.3", "--end-on-success",
           "--stop-at", str(SUCCESS_TARGET), "--stop-patience", "20", "--iterations", "3000"],
          outputs=[f"{TEACHER}/train_summary.json"], gate=_train_ok, timeout_h=11.0),
    Stage("evaluate", "the teacher alone from the recorded start, hub randomised over the full range, 512 copies", "lab",
          ["-m", "grind.rl.evaluate", "plug_usb", SCENE, "--teacher", "{teacher}", "--demo", STATES, "--num-envs", "512",
           "--out", "{run}/eval/teacher.json"],
          outputs=["{run}/eval/teacher.json"],
          gate=json_gate("{run}/eval/teacher.json", lambda e: e["success"] >= SUCCESS_TARGET,
                         ("success", "median_success_s", "milestones"))),
    Stage("video", "16 copies of the teacher on camera, for a person or the QA agent to watch", "lab",
          ["-m", "grind.rl.evaluate", "plug_usb", SCENE, "--teacher", "{teacher}", "--demo", STATES, "--num-envs", "16",
           "--video", "{run}/eval/teacher.mp4", "--video-rows", "4", "--out", "{run}/eval/teacher_video.json"],
          outputs=["{run}/eval/teacher.mp4"]),
]
