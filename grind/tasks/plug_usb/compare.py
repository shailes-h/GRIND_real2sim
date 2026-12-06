"""Real and simulated camera images of the plug_usb replay side by side.

    python -m grind.tasks.plug_usb.compare runs/live/scenes/plug_usb/replay --dataset datasets/live/usb_plug

Reads images.npz from `grind.tasks.plug_usb.replay --video` and the recorded videos of the episode.  Writes
side_by_side.mp4 (rows: real, simulated; columns: top, left wrist, right wrist) and side_by_side.png, a sheet of
six moments.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ...live.episode import LiveEpisode

CAMERAS = (("top", "top"), ("left", "left_wrist"), ("right", "right_wrist"))


def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(image).resize(size, Image.BILINEAR))


def compose(ep: LiveEpisode, sim: dict, i: int, size=(320, 240)) -> np.ndarray:
    k = int(sim["frame"][i])
    real = [_resize(ep.colour(c, k), size) for c, _ in CAMERAS]
    simulated = [_resize(sim[s][i], size) for _, s in CAMERAS]
    return np.concatenate([np.concatenate(real, 1), np.concatenate(simulated, 1)], 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("replay", type=Path)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--rig", type=Path, default=Path("runs/live/rig/rig.json"))
    args = ap.parse_args()
    import av
    from PIL import Image, ImageDraw

    sim = dict(np.load(args.replay / "images.npz"))
    ep = LiveEpisode(args.dataset, args.rig)
    fps = ep.fps / (sim["frame"][1] - sim["frame"][0]) if len(sim["frame"]) > 1 else 1
    with av.open(str(args.replay / "side_by_side.mp4"), "w") as out:
        stream = out.add_stream("libx264", rate=round(fps))
        stream.pix_fmt = "yuv420p"
        stream.width, stream.height = 960, 480
        for i in range(len(sim["frame"])):
            image = Image.fromarray(compose(ep, sim, i))
            draw = ImageDraw.Draw(image)
            draw.text((5, 5), f"real  {sim['frame'][i] / ep.fps:5.1f} s", fill="white")
            draw.text((5, 245), "simulated", fill="white")
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    picks = np.linspace(0, len(sim["frame"]) - 1, 6).astype(int)
    sheet = np.concatenate([compose(ep, sim, i, (213, 160)) for i in picks], 0)
    Image.fromarray(sheet).save(args.replay / "side_by_side.png")
    print(f"wrote {args.replay / 'side_by_side.mp4'} ({len(sim['frame'])} frames) and side_by_side.png")


if __name__ == "__main__":
    main()
