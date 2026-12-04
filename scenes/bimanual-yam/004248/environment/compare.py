"""Side-by-side sheets (real | render) and the head-camera numbers.

    PYTHONPATH=. python scenes/bimanual-yam/004248/environment/compare.py RENDER_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evidence import OUT, ROOT, Evidence
from texture import linear_to_srgb, srgb_to_linear


def main():
    renders, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((OUT / "work/compare.json").read_text())
    E = Evidence()
    report = {}
    for view in data["views"]:
        path = renders / f"{view['name']}.png"
        if not path.exists():
            continue
        real = cv2.imread(str(ROOT / view["real"]))
        rend = cv2.imread(str(path))[..., :3]
        if rend.shape != real.shape:
            rend = cv2.resize(rend, real.shape[1::-1], interpolation=cv2.INTER_AREA)
        tiles = [real, rend]
        if view["name"].startswith("head"):
            bg = np.load(OUT / "work/head_background.npz")
            field = np.load(OUT / "work/head_field.npz")
            gains = np.load(OUT / "work/head_frame_gains.npy")
            # bare desk in THIS frame: not robot (rendered + margin), not an object, below the upstand line, not dark
            free = ~E.robot_mask(E.head, E.episode.state[view["frame"]], grow=14)
            rgb_real, rgb_rend = real[..., ::-1].astype(np.float32), rend[..., ::-1].astype(np.float32)
            free &= (rgb_real.mean(2) > 95) & (rgb_rend.mean(2) > 60)
            free &= cv2.erode(((rgb_real.mean(2) > 95) & (rgb_rend.mean(2) > 60)).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            free[:34] = False
            d = rgb_rend - rgb_real
            report[view["name"]] = dict(
                bare_desk_pixels=int(free.sum()),
                mean_real_rgb=rgb_real[free].mean(0).round(1).tolist(), mean_render_rgb=rgb_rend[free].mean(0).round(1).tolist(),
                mean_diff_rgb=d[free].mean(0).round(1).tolist(), mean_abs_diff_rgb=np.abs(d[free]).mean(0).round(1).tolist())
            # the same after the head camera's smooth shading map is applied to the render (head_shading.py)
            shade = np.load(OUT / "head_camera_shading.npy")
            rend2 = linear_to_srgb(srgb_to_linear(rgb_rend) * shade)
            d2 = rend2 - rgb_real
            report[view["name"]]["with_camera_shading"] = dict(
                mean_diff_rgb=d2[free].mean(0).round(1).tolist(), mean_abs_diff_rgb=np.abs(d2[free]).mean(0).round(1).tolist())
            tiles.append(rend2[..., ::-1].clip(0, 255).astype(np.uint8))
            m = real.copy()
            m[~free] = m[~free] // 3
            tiles.append(m)
        for t, label in zip(tiles, ("real", "render", "render x camera shading", "bare-desk pixels")):
            cv2.putText(t, label, (8, 20), 0, 0.6, (0, 255, 255), 2)
        cv2.imwrite(str(out / f"compare_{view['name']}.jpg"), np.concatenate(tiles, 1), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "head_numbers.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
