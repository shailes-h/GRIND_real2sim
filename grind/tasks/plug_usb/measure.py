"""The USB hub of the plug_usb scene: its shape, where it is, and the wrist cameras' mounts, all from the rig.

    python -m grind.tasks.plug_usb.measure --dataset datasets/live/usb_plug --top-now runs/live/scan/top_now.npz \
        --scans runs/live/scan/hub runs/live/scan/plug runs/live/scan/hub_left --out runs/live/scenes/plug_usb

Shape (`HUB`): from wrist-camera scans (`grind.live.scan`).  In every view the table is a plane in the D405's
own frame and the hub's top face a parallel plane above it: their distance is the hub's height.  The dark
features inside the top face (rocker switches, about 14.5 x 10 mm, and USB-A openings, about 13 x 6 mm) are
located by intersecting their pixel rays with the top-face plane, so sizes and spacings do not depend on where
the arm was.  The values in `HUB` were read this way on the first rig (`features` prints them for a view).

Pose: from the top camera, whose pose comes from the arms themselves (`grind.live.calibrate`).  The hub's
appearance (white top, dark switches and ports at the measured places) is matched to the image on the plane of
its top face; the pose is the one with the best normalised correlation, tried at every shift by one port pitch,
since a row of equal features is otherwise ambiguous.  Done for the episode's first and last frames and for an
image taken now.

Wrist mounts: the arm's forward kinematics put the D405s a few degrees off.  With the hub's pose known from the
top camera, the mount correction of each wrist camera is the one that makes the hub's features project where
the scan views saw them while the table seen in their depth lies on the top camera's table plane.

The hub frame: origin at the centre of its bottom face, x along the row of ports toward the port the plug
starts in, y left of that, z up.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from ...robots.yam import YamStation

SWITCH = (0.0145, 0.0100)       # m, nominal sizes used to tell the two kinds of feature apart
PORT = (0.0131, 0.0059)
TABLE_PLANE = (-0.0241, 0.0027, 0.0061)       # z = a x + b y + c in the station frame, top camera depth of the first rig


def plane_fit(q: np.ndarray, threshold: float = 0.0015, seed: int = 0):
    """RANSAC plane n.p + d = 0 with the normal toward the camera (-z of the optical frame)."""
    rng, best = np.random.default_rng(seed), None
    for _ in range(300):
        s = q[rng.choice(len(q), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inliers = np.abs(q @ n - n @ s[0]) < threshold
        if best is None or inliers.sum() > best.sum():
            best = inliers
    c = q[best].mean(0)
    n = np.linalg.svd(q[best] - c)[2][2]
    if n[2] > 0:
        n = -n
    return n, -n @ c


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v, c = np.cross(a, b), a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class View:
    def __init__(self, npz: Path, lens: dict, T_station_cam: np.ndarray):
        z = np.load(npz)
        self.colour, self.state = z["colour"], z["state"]
        k, T_dc = lens["depth"], np.array(lens["depth_to_color"])
        depth = z["depth"].astype(float) * lens["depth_scale_m"]
        v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
        self.ok = (depth > 0.08) & (depth < 0.45) & (v < 290)          # the fingers fill the bottom of the image
        P = np.stack([(u - k["cx"]) / k["fx"] * depth, (v - k["cy"]) / k["fy"] * depth, depth], -1)
        self.P = P @ T_dc[:3, :3].T + T_dc[:3, 3]
        self.lens, self.T = lens, T_station_cam
        grey = self.colour.astype(float).mean(-1)
        self.table_n, self.table_d = plane_fit(self.P[self.ok & (grey < 110)][::3])
        h = self.P @ self.table_n + self.table_d
        top = self.ok & (grey > 175) & (h > 0.008) & (h < 0.035)
        lab, n = ndimage.label(top)
        self.hub = lab == 1 + np.argmax(ndimage.sum(top, lab, range(1, n + 1)))
        self.top_n, self.top_d = plane_fit(self.P[self.hub][::2], 0.001)
        self.height = float(np.median(h[self.hub]))

    def ray_on_top(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        L = self.lens
        r = np.stack([(u - L["cx"]) / L["fx"], (v - L["cy"]) / L["fy"], np.ones_like(u, float)], -1)
        return r * (-self.top_d / (r @ self.top_n))[..., None]

    def features(self) -> list[dict]:
        """Dark blobs enclosed by the hub's top face: centre (camera frame, on the top face) and size."""
        grey = self.colour.astype(float).mean(-1)
        filled = ndimage.binary_fill_holes(ndimage.binary_closing(self.hub, iterations=6))
        dark = ndimage.binary_opening(filled & ~self.hub & (grey < 100), iterations=1)
        lab, n = ndimage.label(dark)
        e1 = np.cross(self.top_n, [0, 1, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(self.top_n, e1)
        out = []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(xs) < 40:
                continue
            p = self.ray_on_top(xs.astype(float), ys.astype(float))
            q = np.c_[p @ e1, p @ e2]
            axes = np.linalg.svd(q - q.mean(0))[2]
            size = np.ptp((q - q.mean(0)) @ axes.T, axis=0)
            kind = "switch" if size[1] > 0.008 else "port" if size[1] > 0.004 else None
            if kind and abs(size[0] - (SWITCH if kind == "switch" else PORT)[0]) < 0.003:
                out.append(dict(kind=kind, centre=p.mean(0), size=size, pixel=np.array([xs.mean(), ys.mean()])))
        return out

    def correction(self, table_station: np.ndarray) -> np.ndarray:
        """Station-frame 4x4 that moves this view's FK points so its table plane lies on the top camera's."""
        n_w = self.T[:3, :3] @ self.table_n
        n_w = -n_w if n_w[2] < 0 else n_w
        target = np.array([-table_station[0], -table_station[1], 1.0])
        target /= np.linalg.norm(target)
        R = rotation_between(n_w, target)
        # pivot at where the optical axis meets the table
        o, a = self.T[:3, 3], self.T[:3, 2]
        p0 = o + a * (-self.table_d / (self.table_n @ np.array([0, 0, 1.0])))
        C = np.eye(4)
        C[:3, :3], C[:3, 3] = R, p0 - R @ p0
        z_on_plane = table_station @ np.array([p0[0], p0[1], 1.0])
        C[2, 3] += z_on_plane - p0[2]
        return C


# ----- the hub model, measured on the first rig (see the module docstring) -----
HUB = dict(
    size=(0.170, 0.036, 0.0214),     # m, length (x), width (y), height (z)
    pitch=0.0198,                    # m, between neighbouring ports (and switches)
    end_margin=0.014,                # m, from the plug end to the centre of the last port/switch
    switch_y=0.001, port_y=-0.011,   # m, the two rows, across the hub
    ports=7, plug_port=6,            # the plug starts in the port next to the plug end
)


def feature_x(i: int) -> float:
    return HUB["size"][0] / 2 - HUB["end_margin"] - (HUB["ports"] - 1 - i) * HUB["pitch"]


def model_features() -> tuple[np.ndarray, np.ndarray]:
    """(7, 2) switch and (7, 2) port centres in the hub frame (x toward the plug end, y left of it, z up)."""
    x = np.array([feature_x(i) for i in range(HUB["ports"])])
    return np.c_[x, np.full_like(x, HUB["switch_y"])], np.c_[x, np.full_like(x, HUB["port_y"])]




# ----- pose from the top camera -----
class TopCamera:
    def __init__(self, lens: dict, T_station_cam: np.ndarray, table=TABLE_PLANE):
        self.lens, self.T_cam_station = lens, np.linalg.inv(np.asarray(T_station_cam, float))
        self.table = np.asarray(table, float)

    def project(self, P: np.ndarray) -> np.ndarray:
        c = P @ self.T_cam_station[:3, :3].T + self.T_cam_station[:3, 3]
        L = self.lens
        return np.stack([c[:, 0] / c[:, 2] * L["fx"] + L["cx"], c[:, 1] / c[:, 2] * L["fy"] + L["cy"]], 1)


def hub_template(step: float = 0.0015, margin: float = 0.008):
    """Sample points (hub frame, x y) over the top face and a margin of table, their expected brightness (white
    top 1, dark features 0, table 0.35), and which lie on the top face."""
    L, W, _ = HUB["size"]
    gx, gy = np.meshgrid(np.arange(-L / 2 - margin, L / 2 + margin, step), np.arange(-W / 2 - margin, W / 2 + margin, step))
    loc = np.c_[gx.ravel(), gy.ravel()]
    top = (np.abs(loc[:, 0]) <= L / 2) & (np.abs(loc[:, 1]) <= W / 2)
    value = np.where(top, 1.0, 0.35)
    switches, ports = model_features()
    for (x, y) in switches:
        value[(np.abs(loc[:, 0] - x) < SWITCH[0] / 2) & (np.abs(loc[:, 1] - y) < SWITCH[1] / 2)] = 0.0
    for (x, y) in ports:
        value[(np.abs(loc[:, 0] - x) < PORT[0] / 2) & (np.abs(loc[:, 1] - y) < PORT[1] / 2)] = 0.0
    return loc, value, top


def template_points(pose: np.ndarray, loc: np.ndarray, top: np.ndarray, table: np.ndarray) -> np.ndarray:
    c, s = np.cos(pose[2]), np.sin(pose[2])
    xy = loc @ np.array([[c, s], [-s, c]]) + pose[:2]
    return np.c_[xy, table[0] * xy[:, 0] + table[1] * xy[:, 1] + table[2] + np.where(top, HUB["size"][2], 0.0)]


def fit_top_image(image: np.ndarray, camera: TopCamera, guess: np.ndarray, span: float = 0.05, turn_deg: float = 25.0):
    """Hub pose (x, y, yaw) on the table in a top-camera image, and its normalised correlation with the template."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.optimize import minimize
    loc, value, top = hub_template()
    grey = gaussian_filter(np.asarray(image, float).mean(-1), 0.8)
    b = value - value.mean()

    def cost(p):
        uv = camera.project(template_points(p, loc, top, camera.table))
        v = map_coordinates(grey, [uv[:, 1], uv[:, 0]], order=1)
        a = v - v.mean()
        return -(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)

    def local(p0, span, turn, step=0.006, turn_step=4.0):
        best = min(((cost(p), p) for dx in np.arange(-span, span + 1e-9, step) for dy in np.arange(-span, span + 1e-9, step)
                    for dt in np.radians(np.arange(-turn, turn + 1e-9, turn_step)) for p in [p0 + [dx, dy, dt]]), key=lambda t: t[0])
        r = minimize(cost, best[1], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-8))
        return r.x, -r.fun

    pose, score = local(np.asarray(guess, float), span, turn_deg)
    for k in (-2, -1, 1, 2):                      # a row of equal features matches one pitch off as well
        shifted = pose + np.r_[k * HUB["pitch"] * np.cos(pose[2]), k * HUB["pitch"] * np.sin(pose[2]), 0.0]
        p, sc = local(shifted, 0.006, 4.0)
        if sc > score:
            pose, score = p, sc
    return pose, float(score)


def calibrate_wrist(views: list[tuple[Path, str]], lens: dict, calibration: dict, hub_pose: dict, table: np.ndarray) -> dict:
    """Correction C of a wrist camera's mount (camera frame: T_cam = T_cam_fk @ C) that makes the hub's switches
    and ports, at the hub pose the top camera measured, project onto where the wrist views saw them."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    station = YamStation(right_transform=calibration["right_links_transform"])
    ms, mp = model_features()
    c, s = np.cos(hub_pose["yaw"]), np.sin(hub_pose["yaw"])
    R = np.array([[c, -s], [s, c]])
    z = float(table @ np.array([hub_pose["x"], hub_pose["y"], 1.0])) + HUB["size"][2]
    world = {k: np.c_[m @ R.T + [hub_pose["x"], hub_pose["y"]], np.full(len(m), z)] for k, m in (("switch", ms), ("port", mp))}
    seen, tables = [], []
    for npz, arm in views:
        T = station.link_poses(np.load(npz)["state"][None])[f"{arm}_camera"][0]
        view = View(npz, lens, T)
        for f in view.features():
            seen.append((np.linalg.inv(T), f["kind"], f["pixel"]))
        grey = view.colour.astype(float).mean(-1)
        flat = view.P[view.ok & (grey < 110) & (np.abs(view.P @ view.table_n + view.table_d) < 0.002)]
        tables.append((T, flat[np.random.default_rng(len(tables)).choice(len(flat), 150, replace=False)]))

    def project(C, Ti, X):
        p = X @ (np.linalg.inv(C) @ Ti)[:3, :3].T + (np.linalg.inv(C) @ Ti)[:3, 3]
        return np.c_[p[:, 0] / p[:, 2] * lens["fx"] + lens["cx"], p[:, 1] / p[:, 2] * lens["fy"] + lens["cy"]]

    def matrix(x):
        C = np.eye(4)
        C[:3, :3], C[:3, 3] = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:]
        return C

    def residual(x):
        C = matrix(x)
        r = []
        for Ti, kind, pixel in seen:
            d = project(C, Ti, world[kind]) - pixel
            r.append(d[np.argmin((d ** 2).sum(1))])
        for T, pts in tables:              # the table seen in depth lies on the top camera's table plane
            M = T @ C
            w = pts @ M[:3, :3].T + M[:3, 3]
            r.append(2000 * (w[:, 2] - (table[0] * w[:, 0] + table[1] * w[:, 1] + table[2])) / np.sqrt(len(pts) / 5))
        return np.concatenate(r)

    best = None
    for rx in np.radians(np.arange(-12, 13, 3)):
        for ry in np.radians(np.arange(-12, 13, 3)):
            x0 = np.array([rx, ry, 0, 0, 0, 0.0])
            cost = np.sum(np.minimum(np.abs(residual(x0)), 40))
            if best is None or cost < best[0]:
                best = (cost, x0)
    fit = least_squares(residual, best[1], loss="soft_l1", f_scale=3.0)
    r = residual(fit.x)[:2 * len(seen)].reshape(-1, 2)
    return dict(correction=matrix(fit.x).round(6).tolist(), rotation_deg=np.degrees(fit.x[:3]).round(2).tolist(),
                shift_mm=(fit.x[3:] * 1000).round(1).tolist(), median_px=float(np.median(np.linalg.norm(r, axis=1))),
                features=len(seen))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path, required=True, help="the ground-truth episode")
    ap.add_argument("--top-now", type=Path, help="npz with `colour` frames of the top camera taken now")
    ap.add_argument("--scans", type=Path, nargs="*", default=[], help="wrist scans of the hub (for the wrist mounts)")
    ap.add_argument("--rig", type=Path, default=Path("runs/live/rig/rig.json"))
    ap.add_argument("--calibration", type=Path, default=Path("runs/live/rig/calibration.json"))
    ap.add_argument("--guess", type=float, nargs=3, default=(0.27, -0.24, -1.6), help="x y yaw to search around")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from ...live.episode import LiveEpisode
    ep = LiveEpisode(args.dataset, args.rig)
    rig, cal = json.loads(args.rig.read_text()), json.loads(args.calibration.read_text())
    camera = TopCamera(ep.lens("top"), cal["T_station_top"])
    images = dict(gt_initial=ep.colour("top", 0), gt_final=ep.colour("top", len(ep) - 1))
    if args.top_now:
        images["live"] = np.median(np.load(args.top_now)["colour"], 0)
    poses = {}
    for name, image in images.items():
        p, score = fit_top_image(image, camera, np.array(args.guess))
        poses[name] = dict(x=float(p[0]), y=float(p[1]), yaw=float(p[2]), ncc=score)
        print(f"hub {name}: x {p[0]:.4f} y {p[1]:.4f} yaw {np.degrees(p[2]):.1f} deg (correlation {score:.2f})")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hub_poses.json").write_text(json.dumps(poses, indent=1))
    if args.scans:
        if "live" not in poses:
            raise SystemExit("--scans needs --top-now: the hub pose at scan time")
        mounts = {}
        for scan in args.scans:
            record = json.loads((scan / "scan.json").read_text())
            mounts.setdefault(record["arm"], []).extend((scan / f"view_{v['view']:02d}.npz", record["arm"]) for v in record["views"])
        cal["wrist_mount_correction"] = {}
        for arm, views in mounts.items():
            serial = next(a["wrist_camera"] for a in rig["arms"].values() if a["side"] == arm)
            r = calibrate_wrist(views, rig["intrinsics"][serial], cal, poses["live"], np.array(TABLE_PLANE))
            cal["wrist_mount_correction"][arm] = r
            print(f"{arm} wrist mount: turn {r['rotation_deg']} deg, shift {r['shift_mm']} mm, median {r['median_px']:.1f} px")
        args.calibration.write_text(json.dumps(cal, indent=1))


if __name__ == "__main__":
    main()
