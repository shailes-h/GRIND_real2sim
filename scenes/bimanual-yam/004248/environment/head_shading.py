"""Smooth shading map of the head camera: what the real camera does to the bare desk that the render does not
(colour shading of the lens: green centre, pink rim; vignetting; and whatever the light model gets wrong).

    C(u, v) = L_real(u, v) / S_render(u, v)        per channel, linear light

L_real is the smooth field of the head background (texture.py); S_render is a render of the scene through the head
camera with a flat desk colour and no robot, rescaled to the texture's base colour.  Multiply a linear render by C to
compare it with a real head frame.  Where the desk is never seen bare the map is a wide blur of its surroundings.

    PYTHONPATH=. python scenes/bimanual-yam/004248/environment/head_shading.py FLAT_RENDER.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evidence import OUT
from texture import srgb_to_linear

HERE = Path(__file__).parent


def main():
    P = json.loads((HERE / "params.json").read_text())
    base = np.array(json.loads((OUT / "work/texture_report.json").read_text())["base_albedo_linear"])
    flat = srgb_to_linear(cv2.imread(sys.argv[1])[..., 2::-1]) / np.array(P["colors"]["desk_flat"]) * base
    f = np.load(OUT / "work/head_field.npz")
    L, valid = f["L"], f["valid"] & np.isfinite(f["L"]).all(2) & (flat.mean(2) > 0.08)
    valid[:34] = False                                        # the upstand
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    C = np.where(valid[..., None], L / np.maximum(flat, 1e-3), 0).astype(np.float32)
    # normalised blur; where it has no support (under the tray, the arms) fall back to ever wider blurs
    Cs, have = None, None
    for sigma in (20, 60, 180, 600):
        w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
        level = cv2.GaussianBlur(C, (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
        if Cs is None:
            Cs, have = level, np.clip(w / 0.3, 0, 1)
        else:
            Cs = have[..., None] * Cs + (1 - have[..., None]) * level
            have = np.maximum(have, np.clip(w / 0.3, 0, 1))
    np.save(OUT / "head_camera_shading.npy", Cs.astype(np.float32))
    cv2.imwrite(str(OUT / "work/head_camera_shading.png"), cv2.cvtColor((Cs * 128).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("head camera shading: mean", Cs[valid].mean(0).round(3), "min", Cs[valid].min(0).round(2), "max", Cs[valid].max(0).round(2))


if __name__ == "__main__":
    main()
