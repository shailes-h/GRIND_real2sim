"""Scoring of a replay against the real outcome (no simulator)."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grind.sim import score
from grind.sim.scene import TABLE, Scene, SceneObject, corrected


def box(low, high) -> list:
    return [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]


def pose(x=0.0, y=0.0, z=0.0, yaw=0.0, tilt=0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = (Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler("x", tilt, degrees=True)).as_matrix()
    T[:3, 3] = x, y, z
    return T


def item(tmp_path, name, pieces, initial, final, final_support=TABLE, moved=(None, None)) -> SceneObject:
    bundle = tmp_path / name
    bundle.mkdir()
    (bundle / "collision_meshes.json").write_text(json.dumps([dict(object_name=k, vertices=v) for k, v in pieces.items()]))
    return SceneObject(name, bundle, initial, final, TABLE, final_support, moved[1], moved[0])


@pytest.fixture
def tray_and_block(tmp_path):
    """A 20 x 20 cm tray with a 4 mm floor and 2 cm walls, and a 4 x 2 x 2 cm block; real outcome: the cube lies in the tray."""
    tray = {"floor": box((-0.1, -0.1, 0), (0.1, 0.1, 0.004)), "wall_a": box((-0.1, -0.1, 0), (-0.09, 0.1, 0.02)),
            "wall_b": box((0.09, -0.1, 0), (0.1, 0.1, 0.02))}
    cube = {"body": box((-0.02, -0.01, 0), (0.02, 0.01, 0.02))}
    return (item(tmp_path, "tray", tray, pose(0.5), pose(0.5)),
            item(tmp_path, "cube", cube, pose(0.2), pose(0.52, 0.03, 0.004, yaw=30), "tray", (40, 44)))


def test_angles():
    R = Rotation.from_euler("zx", [40, 10], degrees=True).as_matrix()
    assert score.rotation_angle_deg(R, R) == pytest.approx(0, abs=1e-6)
    assert score.rotation_angle_deg(np.eye(3), Rotation.from_euler("y", 25, degrees=True).as_matrix()) == pytest.approx(25)
    assert score.angle_deg(np.array([0, 0, 1.0]), R[:, 2]) == pytest.approx(10)
    assert score.heading_error_deg(pose(yaw=170)[:3, :3], pose(yaw=-170)[:3, :3]) == pytest.approx(-20)


def test_support_is_the_container_the_table_or_nothing(tray_and_block):
    tray, cube = tray_and_block
    others = {"tray": (tray, pose(0.5))}
    assert score.support_of(cube, pose(0.52, 0.03, 0.004), others, 0.0) == ("tray", pytest.approx(0.004))
    assert score.support_of(cube, pose(0.52, 0.03, 0.03), others, 0.0)[0] == "tray"          # leaning in it still counts
    assert score.support_of(cube, pose(0.2), others, 0.0) == (TABLE, pytest.approx(0.0))
    assert score.support_of(cube, pose(0.2, z=0.01), others, 0.0) == (None, pytest.approx(0.01))
    assert score.support_of(cube, pose(0.65, z=0.0), others, 0.0)[0] == TABLE               # beside the tray
    assert score.support_of(tray, pose(0.5), {"cube": (cube, pose(0.52, 0.03, 0.004))}, 0.0)[0] == TABLE


def test_first_moved_needs_a_real_displacement():
    poses = np.stack([pose(0.001 * min(i, 3)) for i in range(20)])
    assert score.first_moved(poses) is None
    poses[12:] = pose(0.006)
    assert score.first_moved(poses) == 12
    poses = np.stack([pose(yaw=5.0 * (i >= 7)) for i in range(20)])
    assert score.first_moved(poses) == 7


def test_hold_spans_short_pauses_of_the_squeeze_only():
    blocked = np.zeros(200, bool)
    blocked[50:80] = blocked[85:120] = blocked[160:170] = True
    assert score.hold_interval(blocked, 0) == (50, 119)
    assert score.hold_interval(blocked, 130) == (160, 169)
    assert score.hold_interval(blocked, 180) is None


def test_a_carried_object_and_a_pushed_one(tray_and_block):
    tray, cube = tray_and_block
    scene = Scene(0.0, (tray, cube))
    T = 100
    lift = 0.05 * np.clip((np.arange(T) - 45) / 10, 0, 1) * np.clip((85 - np.arange(T)) / 10, 0, 1)
    x = 0.2 + 0.32 * np.clip((np.arange(T) - 45) / 35, 0, 1)
    y = 0.03 * np.clip((np.arange(T) - 45) / 35, 0, 1)
    tool = np.stack([pose(x[i], y[i], 0.03 + lift[i]) for i in range(T)])
    tcp = np.stack([tool, np.stack([pose(0.9, 0.5, 0.3)] * T)], axis=1)
    blocked = np.zeros((T, 2), bool)
    blocked[42:88, 0] = True
    carried = np.stack([pose(x[i], y[i], 0.004 * (i > 60) + lift[i], yaw=30.0 * (i > 60)) for i in range(T)])
    trays = np.stack([pose(0.5)] * T)

    good = score.score(scene, np.stack([trays, carried], axis=1), tcp, tcp, blocked, ("left", "right"))["cube"]
    assert good["support_ok"] and good["final_support"] == "tray" and good["at_rest"]
    assert good["final_xy_mm"] == pytest.approx(0, abs=0.1) and good["final_yaw_deg"] == pytest.approx(0, abs=0.1)
    assert good["moved_frame"] == 46 and good["moved_error_frames"] == 2
    assert good["grasp"]["arm"] == "left" and good["grasp"]["frames"] == [42, 87]
    assert good["grasp"]["lifted"] and good["grasp"]["carried"] and good["grasp"]["lift_mm"] == pytest.approx(50, abs=5)

    pushed = carried.copy()
    pushed[:, 2, 3] = 0.0                                   # slides along the table
    pushed[55:, :3, 3] = pushed[55, :3, 3]                  # and is left behind
    bad = score.score(scene, np.stack([trays, pushed], axis=1), tcp, tcp, blocked, ("left", "right"))["cube"]
    assert not bad["grasp"]["lifted"] and not bad["grasp"]["carried"] and bad["grasp"]["lost_frame"] is not None
    assert not bad["support_ok"] and bad["final_xy_mm"] > 20
    assert "WRONG" in score.table({"cube": bad}) and "LOST" in score.table({"cube": bad})


def test_a_correction_moves_and_turns_the_initial_pose():
    T = corrected(pose(0.3, 0.1, 0.0, yaw=20), dict(shift_mm=[2, -3], yaw_deg=180, lift_mm=1.5, model_rotation_deg=[90, 0, 0]))
    np.testing.assert_allclose(T[:3, 3], [0.302, 0.097, 0.0015])
    np.testing.assert_allclose(T[:3, :3], Rotation.from_euler("ZX", [200, 90], degrees=True).as_matrix(), atol=1e-12)
