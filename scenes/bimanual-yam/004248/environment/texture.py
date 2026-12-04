"""Desk-top texture from the head camera.

The head background (background.py) is split into a smooth field L (lighting falloff + the camera's colour shading)
and the wood grain D = image / L.  D is rectified through the calibrated head camera onto the desk plane; texels the
camera never saw (under the tray and the resting right arm, and the desk outside the head view) get mirrored copies
of a clean seen patch.  The texture is base colour x D, so the lighting is not baked in.

    PYTHONPATH=. python scenes/bimanual-yam/004248/environment/texture.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evidence import OUT, Evidence, plane_grid, sample

HERE = Path(__file__).parent
SIGMA_PX = 28          # smooth field: everything coarser than this in the head image is lighting / lens shading
MIN_COUNT = 120         # frames (of 200): pixels seen less often lie under the resting arms, in their shadow
GRAIN_SIGMA = 0.020   # m; coarser variation of the rectified grain is shadow residue / exposure seams, not wood
OUTLIER = 3.5          # x the median grain deviation
OVERLAP = 60           # texels of cross-fade between neighbouring copies of the fill patch along the grain
FEATHER = 0.015        # m, blend between seen and filled grain
PATCH = dict(x=(0.50, 0.85), y=(-0.12, 0.15))     # clean seen rectangle used to fill unseen grain (station m)


def srgb_to_linear(c):
    c = np.asarray(c, np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255.0


def main():
    E = Evidence()
    P = json.loads((HERE / "params.json").read_text())
    desk, T = P["desk"], P["texture"]
    z = np.load(OUT / "work/head_background.npz")
    lin, count = srgb_to_linear(z["image"]), z["count"]
    valid = count >= MIN_COUNT
    # the top of the image shows the upstand, not the desk: keep the desk only
    grid_img = None
    w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), SIGMA_PX)
    L = cv2.GaussianBlur(np.where(valid[..., None], lin, 0), (0, 0), SIGMA_PX) / np.maximum(w, 1e-3)[..., None]
    L[w < 0.05] = np.nan
    D = np.where(valid[..., None], lin / np.maximum(L, 1e-4), 1.0).astype(np.float32)
    np.savez_compressed(OUT / "work/head_field.npz", L=L.astype(np.float32), valid=valid)

    pts = plane_grid(T["x0"], T["x1"], T["y0"], T["y1"], T["res"], desk["top_z"])
    on_desk = (pts[..., 0] < desk["back_x0"] + desk["slope"] * pts[..., 1] - 0.004)
    Dr, ok = sample(E.head, D, pts, mask=~valid)
    seen = ok & on_desk
    seen = cv2.erode(seen.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    k = GRAIN_SIGMA / T["res"]
    wsum = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), k)
    coarse = cv2.GaussianBlur(np.where(seen[..., None], Dr, 0), (0, 0), k) / np.maximum(wsum, 1e-3)[..., None]
    Dr = np.where(seen[..., None], Dr / np.maximum(coarse, 1e-3), 1.0).astype(np.float32)
    # what is left of shadows and of object outlines is much stronger than the grain: treat it as unseen
    dev = cv2.GaussianBlur(np.abs(Dr - 1).max(2), (0, 0), 2.5)
    limit = OUTLIER * np.median(dev[seen])
    bad = cv2.dilate((dev > limit).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    print("grain deviation median %.4f; %.1f%% of the seen texels dropped as shadow/outline residue" % (np.median(dev[seen]), 100 * (bad & seen).sum() / seen.sum()))
    seen &= ~bad
    seen = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_OPEN, np.ones((31, 31), np.uint8)).astype(bool)

    def rows(x): return int(round((T["x1"] - x) / T["res"]))
    def cols(y): return int(round((T["y1"] - y) / T["res"]))
    r0, r1, c0, c1 = rows(PATCH["x"][1]), rows(PATCH["x"][0]), cols(PATCH["y"][1]), cols(PATCH["y"][0])
    patch, pseen = Dr[r0:r1, c0:c1], seen[r0:r1, c0:c1]
    print("fill patch %dx%d texels, seen %.1f%%" % (*patch.shape[:2], 100 * pseen.mean()))
    assert pseen.mean() > 0.995, "the fill patch must be fully seen"
    patch = cv2.inpaint((patch * 128).clip(0, 255).astype(np.uint8), (~pseen).astype(np.uint8), 3, cv2.INPAINT_TELEA) / 128.0
    H, W = Dr.shape[:2]
    # along the grain (y): copies cross-faded over OVERLAP texels; across it (x): mirrored copies
    ramp = np.linspace(0, 1, OVERLAP, dtype=np.float32)[None, :, None]
    body = patch[:, OVERLAP:]
    body[:, -OVERLAP:] = body[:, -OVERLAP:] * (1 - ramp) + patch[:, :OVERLAP] * ramp
    tile = np.concatenate([body, body[::-1]], 0)
    fill = np.tile(tile, (H // tile.shape[0] + 2, W // tile.shape[1] + 2, 1))
    # line the tiling up so that the patch sits on itself
    fill = np.roll(fill, (r0 % tile.shape[0], (c0 + OVERLAP) % tile.shape[1]), (0, 1))[:H, :W]
    a = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), FEATHER / T["res"] / 2)
    a = np.clip((a - 0.5) * 2, 0, 1) * seen
    Dfull = a[..., None] * Dr + (1 - a[..., None]) * fill

    # mean head-camera colour of the bare desk; base_gain is the correction found by rendering (bounce light tint)
    base = lin[valid & (w > 0.9)].mean(0) * np.array(P.get("base_gain", [1, 1, 1]))
    base = base / base.max() * P.get("albedo_max", 0.62)
    tex = linear_to_srgb(Dfull * base)
    out = OUT / "textures"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "desk_top.png"), cv2.cvtColor(tex.round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT / "work/desk_top_seen.png"), (a * 255).astype(np.uint8))
    half = cv2.resize(tex.astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "work/desk_top_preview.jpg"), cv2.cvtColor(half, cv2.COLOR_RGB2BGR))
    # shares
    in_view = sample(E.head, D, pts)[1] & on_desk
    desk_texels = on_desk & (pts[..., 0] > desk["back_x0"] + desk["slope"] * pts[..., 1] - desk["depth"])
    report = dict(base_albedo_linear=base.tolist(),
                  desk_area_m2=float(desk_texels.sum() * T["res"] ** 2),
                  head_view_area_m2=float((in_view & desk_texels).sum() * T["res"] ** 2),
                  seen_share_of_head_view=float((seen & in_view & desk_texels).sum() / max(1, (in_view & desk_texels).sum())),
                  seen_share_of_whole_desk=float((seen & desk_texels).sum() / desk_texels.sum()))
    (OUT / "work/texture_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
