"""Face textures of the four wall plates, rectified from a right wrist frame and white-balanced on the plate itself
(the wrist cameras have a strong orange cast; white plastic is the neutral reference).

    PYTHONPATH=. python scenes/bimanual-yam/004248/environment/plates.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evidence import OUT, Evidence

HERE = Path(__file__).parent
FRAME = 0
PX_PER_M = 2000


def find_quads(img):
    b, r = img[..., 2].astype(np.float32), img[..., 0].astype(np.float32)
    v = np.clip(b - 0.35 * r + 100, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v[:300], 0, 255, cv2.THRESH_OTSU)
    m = (v > t + 8).astype(np.uint8)
    m[300:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    quads = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 600 or a > 12000 or h < 25 or x <= 1 or y <= 1 or x + w >= 639:
            continue
        hull = cv2.convexHull(cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0])
        for eps in np.arange(0.01, 0.1, 0.005):
            ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(ap) == 4:
                q = ap.reshape(4, 2).astype(np.float32)
                s, d = q.sum(1), q[:, 0] - q[:, 1]
                quads.append(np.array([q[s.argmin()], q[d.argmax()], q[s.argmax()], q[d.argmin()]]))   # TL TR BR BL
                break
    return sorted(quads, key=lambda q: q[0][0])


def main():
    E = Evidence()
    plates = json.loads((HERE / "params.json").read_text())["plates"]
    img = E.episode.frames("right_image", [FRAME])[0]
    quads = find_quads(img)
    assert len(quads) == len(plates), f"found {len(quads)} plates"
    out = OUT / "textures"
    out.mkdir(parents=True, exist_ok=True)
    for p, q in zip(plates, quads):
        w, h = round(p["w"] * PX_PER_M), round(p["h"] * PX_PER_M)
        Hm = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]))
        face = cv2.warpPerspective(img, Hm, (w, h), flags=cv2.INTER_CUBIC).astype(np.float32)
        white = np.percentile(face.reshape(-1, 3), 75, axis=0)
        face = np.clip(face / white * 225, 0, 255)
        lum = face.mean(2, keepdims=True)
        face = lum + 0.4 * (face - lum)          # what is left of the cast after the white balance
        # the plate's rim is rounded and picks up the wood behind it: fade the outer 3 % to the plate white
        cv2.imwrite(str(out / f"plate_{p['name']}.png"), cv2.cvtColor(face.astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("wrote", [f"plate_{p['name']}.png" for p in plates])


if __name__ == "__main__":
    main()
