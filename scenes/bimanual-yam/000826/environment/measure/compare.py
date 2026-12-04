"""Real frames next to the renders, and the head-camera numbers: colour difference on the bare table and the
distance between the recorded and the rendered table outline.

    python compare.py [blender|isaac]
"""
import json
import sys

import cv2
import numpy as np

from common import OUT, SCENE, WORK, load
from grind.calib.robot_masks import load_masks
from grind.calib.silhouette import RobotModel, boundary, distance_to, render

prefix = sys.argv[1] if len(sys.argv) > 1 else "blender"
episode, head, station, wrist, layout = load()
views = json.loads((WORK / "views.json").read_text())
renders = OUT / "renders"
report = {}
for key in views:
    path = renders / f"{prefix}_{key}.png"
    if not path.exists():
        continue
    real, sim = cv2.imread(str(WORK / f"real_{key}.png")), cv2.imread(str(path))[..., :3]
    for image, text in ((real, f"real {key}"), (sim, f"{prefix} {key}")):
        cv2.putText(image, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.imwrite(str(OUT / f"compare_{prefix}_{key}.jpg"), np.concatenate([real, sim], 1), [cv2.IMWRITE_JPEG_QUALITY, 92])

key = "head_000"
real = cv2.imread(str(WORK / f"real_{key}.png"))[..., ::-1].astype(float)
sim = cv2.imread(str(renders / f"{prefix}_{key}.png"))[..., :3][..., ::-1].astype(float)
table_sim = cv2.imread(str(renders / f"{prefix}_{key}_table_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
robot = load_masks(episode, "head_image")[0] | render(head, RobotModel(station, 0.004).triangles(episode.state[0]))
occluder = cv2.dilate(robot.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
for name in ("pot", "ball", "tin"):
    m = np.load(SCENE / "masks" / f"{name}.npz")
    h, w = m["head_image_shape"]
    first = np.unpackbits(m["head_image_masks"][0])[:h * w].reshape(h, w)
    occluder |= cv2.dilate(first, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
bare = cv2.erode(table_sim.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & (occluder == 0)
bare[450:] = False
diff = sim - real
low = cv2.GaussianBlur(np.where(bare[..., None], diff, 0), (0, 0), 12) / np.maximum(cv2.GaussianBlur(bare.astype(float), (0, 0), 12), 1e-3)[..., None]
report["bare_table"] = dict(pixels=int(bare.sum()), real_mean_rgb=real[bare].mean(0).round(1).tolist(), render_mean_rgb=sim[bare].mean(0).round(1).tolist(),
                            mean_difference_rgb=diff[bare].mean(0).round(2).tolist(), mean_abs_difference_rgb=np.abs(diff[bare]).mean(0).round(2).tolist(),
                            smoothed_difference_rms_rgb=np.sqrt((low[bare] ** 2).mean(0)).round(2).tolist(),
                            smoothed_difference_p5_p95=[np.percentile(low[bare].mean(1), 5).round(1), np.percentile(low[bare].mean(1), 95).round(1)])
# outline: recorded table mask (SAM 3, 2x) against the rendered table silhouette
m = np.load(SCENE / "masks/table.npz")
h2, w2 = m["initial_shape"]
table_real = np.unpackbits(m["initial_masks"][0])[:h2 * w2].reshape(h2, w2).astype(bool)
scale = w2 // 640
table_sim2 = cv2.resize(table_sim.astype(np.uint8) * 255, (w2, h2), interpolation=cv2.INTER_LINEAR) > 127
near_occluder = cv2.resize(cv2.dilate(occluder, np.ones((25, 25), np.uint8)), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
free = ~near_occluder
free[int(440 * scale):] = False                       # rail and arm bases
free[int(250 * scale):, int(545 * scale):] = False    # leaning panel covers the table's right edge there
# the three sides the head camera sees, away from the arms, the rail and the leaning panel
yy, xx = np.mgrid[:h2, :w2] / scale
sides = dict(far=(yy < 125) & (xx > 75) & (xx < 545), left=(xx < 90) & (yy > 110) & (yy < 330), right=(xx > 500) & (yy > 110) & (yy < 255))
report["table_outline_px"] = {}
for side, window in sides.items():
    e_real, e_sim = boundary(table_real) & free & window, boundary(table_sim2) & free & window
    d = np.concatenate([distance_to(boundary(table_sim2))[e_real], distance_to(boundary(table_real))[e_sim]]) / scale
    report["table_outline_px"][side] = dict(mean=round(float(d.mean()), 2), median=round(float(np.median(d)), 2),
                                            p90=round(float(np.percentile(d, 90)), 2), edge_pixels=int(len(d)))
vis = cv2.resize(real.astype(np.uint8), (w2, h2))
vis[boundary(table_real)] = (255, 0, 255)
vis[boundary(table_sim2)] = (0, 255, 0)
cv2.imwrite(str(OUT / f"compare_{prefix}_table_outline.jpg"), vis[..., ::-1])
heat = np.clip(128 + low.mean(-1) * 4, 0, 255).astype(np.uint8)
heat[~bare] = 0
cv2.imwrite(str(WORK / f"diff_{prefix}_head_000.png"), heat)
(OUT / f"compare_{prefix}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
