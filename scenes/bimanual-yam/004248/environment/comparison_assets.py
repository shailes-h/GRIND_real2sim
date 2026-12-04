"""Things that are not part of the environment but belong in a comparison picture: the posed robot (one GLB per
frame) and the camera poses.  Writes runs/scenes/bimanual-yam-004248/environment/work/compare.json.

    PYTHONPATH=. python scenes/bimanual-yam/004248/environment/comparison_assets.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from evidence import OUT, ROOT, Evidence

VIEWS = [("head", 0), ("head", 600), ("head", 799), ("left", 0), ("left", 552), ("right", 0), ("left", 770)]
# The FK wrist cameras are off by about 4 degrees in this episode (mostly pitch, both arms: the scene sits
# higher in the image than predicted).  Fits against the wall plates (known size) and the head-camera wall line:
WRIST_FIX_DEG = {("left", 0): [-3.85, -0.89, -0.72], ("right", 0): [-4.45, 3.73, 0.22],
                 ("left", 552): [-4.6, -0.89, -0.72],        # by eye on the plates' lower edges
                 ("left", 770): [-3.85, -0.89, -0.72]}       # not measurable in this frame: frame 0's value
LIGHT_LINKS = ("link2", "link3")       # white shells on the real arms


def main():
    E = Evidence()
    work = OUT / "work"
    work.mkdir(parents=True, exist_ok=True)
    views = []
    for cam_name, frame in VIEWS:
        if cam_name == "head":
            cam, state = E.head, E.episode.state[frame]
        else:
            cam, state = E.wrist_cam(cam_name, frame), E.state_at(frame - 1.2)
            T = cam.T_station_cam.copy()
            T[:3, :3] = T[:3, :3] @ cv2.Rodrigues(np.radians(WRIST_FIX_DEG[(cam_name, frame)]))[0]
            cam = cam.moved(T)
        glb = work / f"robot_{frame:04d}_{cam_name}.glb"
        scene = trimesh.Scene()
        for link, mesh in E.station.posed_meshes(state).items():
            light = any(link.endswith(l) for l in LIGHT_LINKS)
            m = trimesh.Trimesh(mesh.vertices[:, [0, 2, 1]] * [1, 1, -1], mesh.faces, process=False)    # glTF is Y up
            scene.add_geometry(m, node_name=("light_" if light else "dark_") + link, geom_name=("light_" if light else "dark_") + link)
        scene.export(glb)
        image = E.episode.frames(f"{cam_name}_image", [frame])[0]
        real = work / f"real_{cam_name}_{frame:04d}.png"
        cv2.imwrite(str(real), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        views.append(dict(name=f"{cam_name}_{frame:04d}", camera=cam.to_dict(), robot=str(glb.relative_to(ROOT)),
                          real=str(real.relative_to(ROOT)), frame=frame))
    objects = []
    for o in E.layout["objects"]:
        objects.append(dict(name=o["name"], glb=o["glb"], initial=o["initial"], final=o["final"],
                            moved_frame=o.get("track", {}).get("moved_frame") if isinstance(o.get("track"), dict) else None))
    (work / "compare.json").write_text(json.dumps(dict(views=views, objects=objects), indent=1))
    print(work / "compare.json")
    for o in E.layout["objects"]:
        t = o.get("track")
        print(o["name"], "track keys:", list(t.keys())[:8] if isinstance(t, dict) else type(t))


if __name__ == "__main__":
    main()
