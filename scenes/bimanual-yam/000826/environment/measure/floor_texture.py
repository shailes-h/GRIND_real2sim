"""Carpet-tile floor texture from the tile classes in `room.py` (flat colours, darker seams, slight tile-to-tile
variation and pile noise).  Writes textures/floor.jpg at 1 cm per texel."""
import cv2
import numpy as np

import room
from common import SRC

RES = 0.01
x0, x1, y0, y1 = room.FLOOR_TEXTURE_EXTENT
xs = np.arange(x1, x0, -RES) - RES / 2
ys = np.arange(y1, y0, -RES) - RES / 2
X, Y = np.meshgrid(xs, ys, indexing="ij")
e1, e2 = room.unit(room.TILE_YAW_DEG), room.unit(room.TILE_YAW_DEG + 90)
d = np.stack([X, Y], -1) - np.array(room.TILE_ORIGIN)
a, b = d @ e1 / room.TILE, d @ e2 / room.TILE
i, j = np.floor(a).astype(int), np.floor(b).astype(int)
colour = np.empty(X.shape + (3,))
colour[:] = room.CARPET_LIGHT
for tiles, value in ((room.TILES_DARK, room.CARPET_DARK), (room.TILES_ORANGE, room.CARPET_ORANGE)):
    for ti, tj in tiles:
        colour[(i == ti) & (j == tj)] = value
rng = np.random.default_rng(826)
per_tile = rng.uniform(0.96, 1.04, (64, 64))[i % 64, j % 64]
seam = np.minimum(np.minimum(a - i, 1 - (a - i)), np.minimum(b - j, 1 - (b - j))) * room.TILE < 0.004
pile = cv2.GaussianBlur(rng.normal(0, 1, X.shape), (0, 0), 0.7) * 0.05 + 1
linear = colour * (per_tile * pile * np.where(seam, 0.85, 1.0))[..., None]
srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.clip(linear, 0, 1) ** (1 / 2.4) - 0.055) * 255
(SRC / "textures").mkdir(exist_ok=True)
cv2.imwrite(str(SRC / "textures/floor.jpg"), np.clip(srgb, 0, 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
print("floor texture", srgb.shape)
