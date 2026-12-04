"""Table albedo from the rectified head mosaic (`table_texture.py`): lighting divided out, leftovers and unseen parts filled.

The laminate is one material, so its low-frequency brightness and colour variation in the mosaic is lighting (soft
static shadows of the parked arms, the falloff of the ceiling lights, the mirror image of one ceiling light), not
albedo.  albedo = base colour x grain, grain = mosaic / low-pass(mosaic) in linear light, limited to +-7 %.
Texels never seen cleanly (under the pot, the parked left arm, the rail strip, leftovers of cables and of the pot
handle) get grain copied from clean texels shifted across the grain direction.  Writes textures/table_albedo.jpg
and work/table_texture.json (shares of real and filled texels, base colour).
"""
import json

import cv2
import numpy as np

from common import SRC, WORK, load
import room
from table_texture import RES, X0, X1, Y0, Y1

NEAR_EDGE_X = room.TABLE_NEAR_EDGE_X     # assumed: the near edge of the top is hidden under the rail
episode, head, station, wrist, layout = load()


def to_linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255.0


def texel(xy):
    return np.array([(Y1 - xy[1]) / RES, (X1 - xy[0]) / RES])       # column, row


raw = cv2.imread(str(WORK / "table_raw.png"))[..., ::-1].astype(np.float64)
count = np.load(WORK / "table_count.npy")
c = json.loads((SRC / "measure/table_outline.json").read_text())
far_l, far_r = np.array(c["far_left"]), np.array(c["far_right"])
outline = np.array([far_l, far_r, c["near_right"], c["near_left"]])
table = np.zeros(raw.shape[:2], np.uint8)
cv2.fillPoly(table, [np.round([texel(p) for p in outline]).astype(np.int32)], 1)
table = table.astype(bool)
inner = cv2.erode(table.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
visible_rows = np.arange(raw.shape[0])[:, None] < (X1 - 0.062) / RES          # beyond this the rail covers the top

lin = to_linear(raw)
good = inner & (count >= 8) & visible_rows
SIGMA = (60, 18)             # texels along the grain (columns, y) and across it (rows, x)
for _ in range(2):
    w = cv2.GaussianBlur(good.astype(np.float64), (0, 0), sigmaX=SIGMA[0], sigmaY=SIGMA[1])
    low = cv2.GaussianBlur(lin * good[..., None], (0, 0), sigmaX=SIGMA[0], sigmaY=SIGMA[1]) / np.maximum(w, 1e-6)[..., None]
    ratio = lin / np.maximum(low, 1e-6)
    lum = ratio.mean(-1)
    bad = np.abs(cv2.GaussianBlur(lum, (0, 0), 1.5) - 1) > 0.10          # leftovers of cables and of the pot handle
    bad = cv2.dilate((bad & good).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    good &= ~bad
real = good & (w > 0.6)        # where the low-pass is supported by clean texels on most sides
grain = np.clip(ratio, 0.93, 1.07)
# fill: grain of the far band of the top (clean in every column), mirrored down the rows
r0, r1 = int((X1 - far_l[0]) / RES) + 15, int((X1 - far_l[0]) / RES) + 175
band = grain[r0:r1]
assert real[r0:r1].mean() > 0.75, real[r0:r1].mean()
band = np.where(real[r0:r1, :, None], band, 1.0)
period = np.concatenate([band, band[::-1]])
tiled = np.concatenate([period] * (raw.shape[0] // len(period) + 2))[:raw.shape[0]]
cols = np.flatnonzero(inner.any(0))
tiled[:, :cols[0] + 12] = tiled[:, cols[0] + 12:cols[0] + 13]          # the band does not reach the table's sides everywhere
tiled[:, cols[-1] - 12:] = tiled[:, cols[-1] - 13:cols[-1] - 12]
soft = cv2.GaussianBlur(cv2.erode(real.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float64), (0, 0), 5)[..., None]
out = tiled * (1 - soft) + grain * soft
# fine wood grain: the head camera cannot resolve it (1.5 mm per pixel), the wrist cameras show straight streaks along y.
# Synthetic, about +-1.5 %: fibres 1 texel wide and broader bands, both drawn out along the columns.
rng = np.random.default_rng(826)
fibres = cv2.GaussianBlur(rng.normal(0, 1, raw.shape[:2]), (0, 0), sigmaX=70, sigmaY=0.8)
bands = cv2.GaussianBlur(rng.normal(0, 1, raw.shape[:2]), (0, 0), sigmaX=160, sigmaY=5)
out = out * (1 + 0.010 * fibres / fibres.std() + 0.008 * bands / bands.std())[..., None]
base = np.median(lin[real], axis=0)             # as lit and as exposed by the head camera; rescaled when the lights are fitted
albedo_base = base * room.TABLE_REFLECTANCE / (base @ [0.2126, 0.7152, 0.0722])
albedo = to_srgb(out * albedo_base)
(SRC / "textures").mkdir(exist_ok=True)
cv2.imwrite(str(SRC / "textures/table_albedo.jpg"), albedo[..., ::-1].astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(str(WORK / "table_real_mask.png"), (real * 255).astype(np.uint8))
np.save(WORK / "table_low.npy", low.astype(np.float32))
seen_part = table & visible_rows
stats = dict(extent=dict(x0=X0, x1=X1, y0=Y0, y1=Y1, res=RES), near_edge_x_assumed=NEAR_EDGE_X,
             outline=outline.tolist(), observed_linear=base.tolist(), albedo_linear=albedo_base.tolist(), base_srgb=to_srgb(base).tolist(),
             real_share_of_whole_top=float(real[table].mean()), filled_share_of_whole_top=float(1 - real[table].mean()),
             real_share_of_top_beyond_rail=float(real[seen_part].mean()),
             hidden_under_rail_share=float((table & ~visible_rows).sum() / table.sum()))
(WORK / "table_texture.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
vis = albedo.copy()
vis[~table] *= 0.4
cv2.imwrite(str(WORK / "table_albedo_preview.jpg"), vis[..., ::-1].astype(np.uint8))
