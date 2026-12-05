"""The reference calibration of the bimanual YAM stations: what the stations share, measured once.

The RoboColosseum stations are copies of one design; they differ a little in where the head camera hangs and how
far apart the arm bases are.  The reference holds the robot-level constants (wrist camera mounts and intrinsics,
gripper force, pad friction, joint servo gains, arm corrections) and the nominal head camera and arm spacing, so
that each episode only fits a small delta from it (`grind.calib.head`, `grind.calib.wrist`; `--full` fits from
scratch).  It is derived from per-episode full calibrations (runs/calib/<uid>/{head,wrist,arm}.json):

    python -m grind.robots.reference runs/calib/bimanual-yam-000826 runs/calib/bimanual-yam-004248

Consensus rules: head camera pose = rotation mean and position mean, focal = geometric mean; right base offset =
mean; wrist mount = mean of the finger calibrations (`correction`, before any object refinement, so every episode
contributes the same kind of measurement); physical constants are those of `grind.sim.control` (not measured per
episode).  Where the episodes disagree by more than DISAGREE the record lists it under `disagreements`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .yam import ARMS

DEFAULT = Path(__file__).resolve().parent / "reference" / "bimanual_yam.json"
# Spread (max - min over the episodes) above which a quantity is reported as a disagreement.
DISAGREE = dict(head_rotation_deg=1.0, head_position_mm=10.0, head_focal_rel=0.03, right_base_mm=5.0,
                wrist_rotation_deg=1.0, wrist_shift_mm=2.0, wrist_focal_rel=0.03, wrist_delay_frames=0.5)


def load(path: Path | str | None = None) -> dict:
    return json.loads(Path(path or DEFAULT).read_text())


def wrist_vector(reference: dict, arm: str) -> np.ndarray:
    """The reference wrist mount of `arm` as `grind.calib.wrist`'s parameter vector (relative to the station model)."""
    from ..calib.robot_masks import D405_FOCAL
    c = reference["wrist"][arm]["correction"]
    return np.concatenate([np.radians(c["rotation_deg"]), np.array(c["shift_mm"]) / 1000,
                           [np.log(c["focal_px"] / D405_FOCAL), c["image_delay_frames"]]])   # focal_px is at 640 wide


def _finger_correction(arm_record: dict) -> dict:
    """The finger-only calibration of one wrist record, also when it has been refined on objects since."""
    return arm_record.get("refined", {}).get("correction_before", arm_record["correction"])


def _spread(values) -> float:
    v = np.asarray(values, float)
    return float(np.max(np.ptp(v, axis=0))) if v.ndim > 1 else float(np.ptp(v))


def build(calib_dirs: list[Path]) -> dict:
    """Consensus of the per-episode calibrations in `calib_dirs` (each holding head.json, wrist.json, arm.json)."""
    from ..sim import control
    heads = [json.loads((d / "head.json").read_text()) for d in calib_dirs]
    wrists = [json.loads((d / "wrist.json").read_text()) for d in calib_dirs]
    arms = [json.loads(p.read_text()) for d in calib_dirs if (p := d / "arm.json").exists()]
    names = [h["episodes"][0] for h in heads]
    notes = []

    def note(what: str, spread: float, limit: float, unit: str, extra: str = ""):
        if spread > limit:
            notes.append(f"{what}: episodes differ by {spread:.3g} {unit} (> {limit} {unit}){extra}")

    # head camera and arm spacing: the per-station part, kept as the nominal values the delta starts from
    T = np.array([h["camera"]["T_station_cam"] for h in heads])
    rot = Rotation.from_matrix(T[:, :3, :3])
    mean_rot = rot.mean()
    T_mean = np.eye(4)
    T_mean[:3, :3], T_mean[:3, 3] = mean_rot.as_matrix(), T[:, :3, 3].mean(0)
    fx = np.array([h["camera"]["fx"] for h in heads])
    cam0 = heads[0]["camera"]
    camera = cam0 | dict(fx=float(np.exp(np.log(fx).mean())), fy=float(np.exp(np.log(fx).mean())), T_station_cam=T_mean.tolist())
    rot_dev = np.degrees((mean_rot.inv() * rot).magnitude())
    note("head camera rotation", 2 * rot_dev.max(), DISAGREE["head_rotation_deg"], "deg")
    note("head camera position", 1000 * _spread(T[:, :3, 3]), DISAGREE["head_position_mm"], "mm")
    note("head camera focal", np.ptp(fx) / fx.mean(), DISAGREE["head_focal_rel"], "(relative)",
         " - focal and camera distance trade off in the silhouette fit")
    offsets = np.array([h["right_base_offset"] for h in heads])
    note("right base offset", 1000 * _spread(offsets), DISAGREE["right_base_mm"], "mm")

    # wrist cameras: robot-level (same printed mount, same D405)
    wrist = {}
    for arm in ARMS:
        corr = [_finger_correction(w[arm]) for w in wrists]
        r = np.array([c["rotation_deg"] for c in corr])
        sh = np.array([c["shift_mm"] for c in corr])
        f = np.array([c["focal_px"] for c in corr])
        d = np.array([c["image_delay_frames"] for c in corr])
        delays_measured = [w[arm]["calibrated"].get("scene_matches_used", False) for w in wrists]
        delay = float(d[delays_measured].mean()) if any(delays_measured) else float(d.mean())
        mean = dict(rotation_deg=r.mean(0).round(3).tolist(), shift_mm=sh.mean(0).round(2).tolist(),
                    focal_px=round(float(np.exp(np.log(f).mean())), 2), image_delay_frames=round(delay, 2))
        note(f"{arm} wrist mount rotation", _spread(r), DISAGREE["wrist_rotation_deg"], "deg")
        note(f"{arm} wrist mount shift", _spread(sh), DISAGREE["wrist_shift_mm"], "mm")
        note(f"{arm} wrist focal", np.ptp(f) / f.mean(), DISAGREE["wrist_focal_rel"], "(relative)")
        note(f"{arm} wrist image delay", np.ptp(d), DISAGREE["wrist_delay_frames"], "frames",
             " - the delay is only measured where scene matches are usable")
        refined = [n for n, w in zip(names, wrists) if w[arm].get("refined", {}).get("accepted")]
        wrist[arm] = dict(correction=mean, per_episode={n: c for n, c in zip(names, corr)},
                          refined_on_objects_in=refined, intrinsics=wrists[0][arm]["intrinsics"] | dict(fx=mean["focal_px"], fy=mean["focal_px"]))

    arm_corr = {}
    for arm in ARMS:
        accepted = [a[arm].get("accepted") for a in arms]
        arm_corr[arm] = dict(joint_offset_deg=[0.0] * 6, sag_deg_per_nm=[0.0] * 6, accepted_in_episodes=accepted,
                             note="no arm model was accepted on held-out evidence in any episode: none applied")
        if any(accepted):
            notes.append(f"{arm} arm: a joint model was accepted in some episodes ({accepted}); the reference applies none")

    return dict(
        name="bimanual_yam", derived_from=names,
        head=dict(camera=camera, per_episode={n: dict(fx=round(float(x), 2), rotation_from_reference_deg=round(float(dv), 3),
                                                      position=t.round(4).tolist(), camera=h["camera"])
                                              for n, x, dv, t, h in zip(names, fx, rot_dev, T[:, :3, 3], heads)}),
        station=dict(right_base_offset=offsets.mean(0).tolist(), right_base_yaw=0.0,
                     per_episode={n: o.round(4).tolist() for n, o in zip(names, offsets)}),
        wrist=wrist, arm=arm_corr,
        gripper=dict(clamp_force_n=control.CLAMP_FORCE, finger_stiffness_n_per_m=control.FINGER_STIFFNESS,
                     finger_damping_n_s_per_m=control.FINGER_DAMPING, finger_max_force_n=control.FINGER_MAX_FORCE,
                     squeeze_depth_m=control.SQUEEZE_DEPTH),
        pad_friction=dict(static=control.PAD_STATIC_FRICTION, dynamic=control.PAD_DYNAMIC_FRICTION),
        servo=dict(real_kp=list(control.REAL_KP), real_kd=list(control.REAL_KD), arm_stiffness=control.ARM_STIFFNESS,
                   arm_damping=control.ARM_DAMPING, arm_max_effort=list(control.ARM_MAX_EFFORT),
                   arm_max_speed=list(control.ARM_MAX_SPEED)),
        physics_note="gripper, pad friction and servo values are the vendor / simulation constants of grind.sim.control; "
                     "no episode measures them, so both episodes agree by construction",
        disagreements=notes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("calib_dirs", nargs="+", type=Path, help="per-episode calibration folders (runs/calib/<uid>)")
    ap.add_argument("--out", type=Path, default=DEFAULT)
    args = ap.parse_args()
    record = build(args.calib_dirs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print("\n".join(record["disagreements"]))
    print(args.out)


if __name__ == "__main__":
    main()
