"""Score a replay's objects against what the real objects did.

Pure numpy (no simulator).  Ground truth is the scene layout (`grind.sim.scene`): each object's final pose and
support, and the frames between which it was first seen to move; plus the recording itself for the grasp: while
the real gripper is stalled on an object, the object travels with the tool.

Per object:
    settle_mm, settle_deg       how far it moved from the layout's initial pose before the replay started
    final_xy_mm, final_z_mm     simulated minus real final position: horizontal distance, height difference
    final_tilt_deg              angle between the simulated and the real vertical axis of the model, and
    final_yaw_deg               heading error about the vertical (both None for a ball)
    final_support               what it rests on at the end (TABLE, an object's name, or None), `real_support`,
                                `support_ok`; `rest_height_mm`: its lowest point above the support's underside;
                                `at_rest`
    moved_frame                 first recorded frame at which it is MOVED_MM / MOVED_DEG from where it settled;
                                `real_moved_between` (frames); `moved_error_frames`: 0 inside that interval
    grasp                       only for an object the real gripper carried (see `hold_interval`): arm, frames,
                                `real_lift_mm` (rise the object would have had riding rigidly in the real
                                tool), `lift_mm` (rise of the object), `height_rms_mm` between the two profiles, `carried_fraction` (share of the
                                hold in which the object stays within CARRIED_MM of where it was in the gripper
                                when the hold began), `lost_frame`, and `lifted` / `carried` verdicts

No measure has a tolerance for near misses; the verdict thresholds are stated here and are physical (an object
is carried or it is not).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from .scene import TABLE, Scene, SceneObject

MOVED_MM, MOVED_DEG = 4.0, 4.0      # the layout calls an object moved at 4 px of outline shift (about 4 mm)
REST_MM = 1.0                       # travel over the last REST_FRAMES frames below which an object is at rest
REST_FRAMES = 10
ON_MM = 3.0                         # lowest point within this of the table plane: resting on the table
CARRIED_MM = 15.0                   # an object that slips further than this inside the gripper is not carried
LIFTED_SHARE = 0.5                  # the object must rise at least this share of the real lift
HOLD_GAP = 15                       # frames (0.5 s) without squeezing that end a hold
REACH_M = 0.08                      # the gripper that stalls within this distance of the object is holding it


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between unit vectors (..., 3)."""
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)))


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Angle of the rotation between (..., 3, 3) matrices."""
    trace = np.einsum("...ij,...ij->...", Ra, Rb)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1.0, 1.0)))


def heading_error_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Difference of the headings (direction of the model's x axis seen from above), in (-180, 180]."""
    d = np.degrees(np.arctan2(Ra[1, 0], Ra[0, 0]) - np.arctan2(Rb[1, 0], Rb[0, 0]))
    return float((d + 180) % 360 - 180)


def is_ball(pieces: dict[str, np.ndarray]) -> bool:
    """A single piece whose many vertices all lie at one distance from its centre (a box has only eight)."""
    points = np.concatenate(list(pieces.values()))
    radius = np.linalg.norm(points - (points.max(0) + points.min(0)) / 2, axis=1)
    return bool(len(pieces) == 1 and len(points) > 8 and radius.std() < 0.02 * radius.mean())


def floor_pieces(pieces: dict[str, np.ndarray]) -> np.ndarray:
    """Vertices of the collision pieces that make up the model's floor: those that stay in its lowest fifth."""
    points = np.concatenate(list(pieces.values()))
    low, height = points[:, 2].min(), np.ptp(points[:, 2])
    floor = [v for v in pieces.values() if v[:, 2].max() <= low + 0.2 * height]
    return np.concatenate(floor) if floor else points


def inside_footprint(points_xy: np.ndarray, outline_xy: np.ndarray) -> np.ndarray:
    """Which (N, 2) points lie inside the convex hull of (M, 2) outline points."""
    hull = ConvexHull(outline_xy)
    return (points_xy @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9).all(axis=1)


def support_of(item: SceneObject, pose: np.ndarray, others: dict[str, tuple[SceneObject, np.ndarray]], table_z: float):
    """What `item` (at 4x4 `pose`) rests on, and the height of its lowest point above that support's underside (m).

    An object rests in another when the centre of its collision geometry is over the other's floor and below
    its top, and no part of it is lower than the other's underside; on the table when its lowest point is within ON_MM of the plane; otherwise on nothing known.
    """
    points = np.concatenate(list(item.collision_pieces().values())) @ pose[:3, :3].T + pose[:3, 3]
    centre, lowest = (points.max(0) + points.min(0)) / 2, points[:, 2].min()
    for name, (other, other_pose) in others.items():
        local = (centre - other_pose[:3, 3]) @ other_pose[:3, :3]
        pieces = other.collision_pieces()
        floor = floor_pieces(pieces)
        top = np.concatenate(list(pieces.values()))[:, 2].max()
        underside = (floor @ other_pose[:3, :3].T + other_pose[:3, 3])[:, 2].min()
        if inside_footprint(local[None, :2], floor[:, :2])[0] and local[2] <= top + np.ptp(points[:, 2]) and lowest >= underside:
            return name, float(lowest - underside)
    if abs(lowest - table_z) <= ON_MM / 1000:
        return TABLE, float(lowest - table_z)
    return None, float(lowest - table_z)


def first_moved(poses: np.ndarray) -> int | None:
    """First frame of (T, 4, 4) poses that is MOVED_MM or MOVED_DEG away from the first one."""
    shift = 1000 * np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1)
    turn = rotation_angle_deg(poses[:, :3, :3], poses[:1, :3, :3])
    moved = np.flatnonzero((shift > MOVED_MM) | (turn > MOVED_DEG))
    return int(moved[0]) if len(moved) else None


def hold_interval(blocked: np.ndarray, start: int) -> tuple[int, int] | None:
    """Frames [first, last] of the hold that begins with the first blocked frame at or after `start`.

    Interruptions of the squeeze of up to HOLD_GAP frames (the policy easing its grip) do not end the hold.
    """
    frames = start + np.flatnonzero(blocked[start:])
    if not len(frames):
        return None
    ends = np.flatnonzero(np.diff(frames) > HOLD_GAP)
    return int(frames[0]), int(frames[ends[0]] if len(ends) else frames[-1])


def grasp(item_poses: np.ndarray, tcp: np.ndarray, real_tcp: np.ndarray, hold: tuple[int, int]) -> dict:
    """How the object travelled during the real hold.

    item_poses (T, 4, 4) simulated object; tcp, real_tcp (T, 4, 4) simulated and recorded tool centre of the
    holding arm.
    """
    first, last = hold
    frames = slice(first, last + 1)
    in_tool = np.einsum("nji,nj->ni", tcp[frames, :3, :3], item_poses[frames, :3, 3] - tcp[frames, :3, 3])
    slip = 1000 * np.linalg.norm(in_tool - in_tool[0], axis=1)
    lost = np.flatnonzero(slip > CARRIED_MM)
    rise = 1000 * (item_poses[frames, 2, 3] - item_poses[first, 2, 3])
    riding = real_tcp[frames] @ (np.linalg.inv(tcp[first]) @ item_poses[first])
    real_rise = 1000 * (riding[:, 2, 3] - riding[0, 2, 3])
    carried_fraction = float((slip <= CARRIED_MM).mean())
    return dict(frames=[first, last], real_lift_mm=round(float(real_rise.max()), 1), lift_mm=round(float(rise.max()), 1),
                height_rms_mm=round(float(np.sqrt(((rise - real_rise) ** 2).mean())), 1),
                carried_fraction=round(carried_fraction, 3), lost_frame=first + int(lost[0]) if len(lost) else None,
                lifted=bool(rise.max() >= LIFTED_SHARE * real_rise.max()), carried=not len(lost))


def score(scene: Scene, object_poses: np.ndarray, tcp: np.ndarray, real_tcp: np.ndarray, blocked: np.ndarray,
          arms: tuple[str, ...]) -> dict:
    """Scores of every object of `scene`.

    All arrays are per recorded frame: object_poses (T, objects, 4, 4); tcp and real_tcp (T, arms, 4, 4);
    blocked (T, arms): `grind.sim.control.blocked` of the recorded grippers.
    """
    final = {o.name: (o, object_poses[-1, i]) for i, o in enumerate(scene.objects)}
    real_final = {o.name: (o, o.final) for o in scene.objects}
    out = {}
    for i, item in enumerate(scene.objects):
        poses, ball = object_poses[:, i], is_ball(item.collision_pieces())
        last = poses[-1]
        support, height = support_of(item, last, {n: v for n, v in final.items() if n != item.name}, scene.table_z)
        row = dict(
            settle_mm=round(1000 * float(np.linalg.norm(poses[0, :3, 3] - item.initial[:3, 3])), 2),
            settle_deg=round(float(rotation_angle_deg(poses[0, :3, :3], item.initial[:3, :3])), 2),
            final_xy_mm=round(1000 * float(np.linalg.norm(last[:2, 3] - item.final[:2, 3])), 1),
            final_z_mm=round(1000 * float(last[2, 3] - item.final[2, 3]), 1),
            final_tilt_deg=None if ball else round(float(angle_deg(last[:3, 2], item.final[:3, 2])), 1),
            final_yaw_deg=None if ball else round(heading_error_deg(last[:3, :3], item.final[:3, :3]), 1),
            final_support=support, real_support=item.final_support, support_ok=support == item.final_support,
            rest_height_mm=round(1000 * height, 1),
            at_rest=bool(1000 * np.linalg.norm(poses[-REST_FRAMES:, :3, 3] - last[:3, 3], axis=1).max() < REST_MM))
        row["moved_frame"] = first_moved(poses)
        row["real_moved_between"] = [item.still_until, item.moved_frame]
        if item.moved_frame is not None and row["moved_frame"] is not None:
            row["moved_error_frames"] = int(max(item.still_until - row["moved_frame"], row["moved_frame"] - item.moved_frame, 0))
        if item.moved_frame is not None:
            # the gripper that stalls next to the object around the time it first moves is the one that carries it
            start = max(item.still_until - 30, 0)
            for a, arm in enumerate(arms):
                hold = hold_interval(blocked[:, a], start)
                if hold and hold[0] <= item.moved_frame + 30 and \
                        np.linalg.norm(real_tcp[hold[0], a, :3, 3] - item.initial[:3, 3]) < REACH_M:
                    row["grasp"] = dict(arm=arm, **grasp(poses, tcp[:, a], real_tcp[:, a], hold))
        out[item.name] = row
    return out


def table(scores: dict) -> str:
    """The scores as a short text table."""
    lines = [f"{'object':12s} {'settle':>7s} {'final xy':>9s} {'z':>6s} {'tilt':>6s} {'yaw':>7s}  {'support (real)':22s} "
             f"{'moved (real)':18s} grasp"]
    for name, r in scores.items():
        tilt, yaw = ("-" if r[k] is None else f"{r[k]:.1f}" for k in ("final_tilt_deg", "final_yaw_deg"))
        support = f"{r['final_support']} ({r['real_support']}){'' if r['support_ok'] else ' WRONG'}"
        moved = f"{r['moved_frame']} ({r['real_moved_between'][0]}-{r['real_moved_between'][1]})"
        g = r.get("grasp")
        held = "" if g is None else (f"{g['arm']} {g['frames'][0]}-{g['frames'][1]}: lift {g['lift_mm']:.0f}/{g['real_lift_mm']:.0f} mm, "
                                     f"carried {100 * g['carried_fraction']:.0f} %"
                                     + ("" if g["carried"] else f", LOST at {g['lost_frame']}"))
        lines.append(f"{name:12s} {r['settle_mm']:5.2f}mm {r['final_xy_mm']:7.1f}mm {r['final_z_mm']:6.1f} {tilt:>6s} {yaw:>7s}  "
                     f"{support:22s} {moved:18s} {held}")
    return "\n".join(lines)
