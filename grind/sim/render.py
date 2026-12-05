"""Render an accepted replay: videos of the head and wrist cameras and the head robot mask, without running physics.

    $GRIND_ISAACSIM6_PYTHON -m grind.sim.render runs/replay/000826

Reads what `grind.sim.replay` (physics only) wrote to that folder - replay.npz and, in tracking.json, the episode,
corrections and options it was run with - rebuilds the same stage, puts every robot link and object at its
simulated pose of each recorded frame and adds <camera>.mp4, head_mask.npz and render.json (`grind.sim.playback`).
"""
import argparse
import json
import os
import traceback
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("replay", type=Path, help="output folder of grind.sim.replay")
parser.add_argument("--spp", type=int, default=None, help="path-traced samples per pixel (default: grind.sim.cameras.SAMPLES_PER_FRAME); "
                    "a draft at 8 takes about a sixth of the time")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb
import isaacsim.core.experimental.utils.app as app_utils
import numpy as np

from grind.calib import head
from grind.data.episode import Episode
from grind.robots.yam import YamStation
from grind.scene.spec import ROOT
from grind.sim import playback
from grind.sim import station as sim_station
from grind.sim.scene import Scene


def main():
    report_path = args.replay / "tracking.json"
    report = json.loads(report_path.read_text())
    episode = Episode(ROOT / "episodes" / report["episode"])
    calib = head.OUT_DIR / report["episode"].replace("/", "-")
    head_camera, station = head.load(calib / "head.json")
    corrections = json.loads((ROOT / report["corrections_file"]).read_text()) if report.get("corrections_file") else {}
    if corrections.get("robot"):
        station = YamStation(right_base_offset=station.right_base_offset + np.array(corrections["robot"]["right_base_shift_mm"]) / 1000)
    scene = Scene(playback.FREE_PLANE_Z) if report.get("robot_only") else Scene.load(report["episode"], corrections.get("objects"))
    stage = sim_station.build(station, scene)
    cameras = playback.add_cameras(stage, head_camera, json.loads((calib / "wrist.json").read_text()))
    carb.settings.get_settings().set_bool("/app/player/playSimulations", False)      # the timeline runs, physics does not
    app_utils.play(commit=True)
    timing = playback.render(args.replay, stage, cameras, scene, episode.meta["fps"], args.spp or playback.SAMPLES_PER_FRAME)
    report["rendered"] = True
    report_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception:      # Kit would otherwise swallow the error and exit 0
        traceback.print_exc()
        os._exit(1)
    app.close()
