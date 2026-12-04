"""Cameras and posed robot meshes for the comparison renders: work/views.json, work/robot_<frame>_{dark,white}.ply
and the recorded frames as work/real_<view>.png."""
import json

import cv2
import numpy as np
import trimesh

from common import WORK, delayed_state, frames, load, wrist_cam

VIEWS = [("head", 0), ("head", 330), ("head", 600), ("right", 0), ("right", 521), ("right", 243), ("right", 486), ("right", 690),
         ("left", 0), ("left", 243)]
episode, head, station, wrist, layout = load()
out = {}
for cam_name, f in VIEWS:
    if cam_name == "head":
        cam, state = head, episode.state[f]
    else:
        cam = wrist_cam(episode, station, wrist, cam_name, f)
        state = delayed_state(episode, f, wrist[cam_name]["correction"]["image_delay_frames"])
    key = f"{cam_name}_{f:03d}"
    groups = {"dark": [], "white": []}
    for link, mesh in station.posed_meshes(state).items():
        groups["white" if link.endswith(("link2", "link3")) else "dark"].append(mesh)
    for colour, meshes in groups.items():
        trimesh.util.concatenate(meshes).export(WORK / f"robot_{key}_{colour}.ply")
    cv2.imwrite(str(WORK / f"real_{key}.png"), np.array(frames(episode, f"{cam_name}_image")[f])[..., ::-1])
    out[key] = dict(camera=cam.to_dict(), frame=f, image=cam_name)
(WORK / "views.json").write_text(json.dumps(out, indent=1))
print(list(out))
