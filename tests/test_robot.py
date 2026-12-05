"""Robot model: sim URDF, forward kinematics, state mapping and meshes. Needs the i2rt submodule."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grind.robots.sim_urdf import VENDOR_URDF, build_sim_urdf, finger_collision
from grind.robots.urdf import Urdf, rpy_matrix
from grind.robots.yam import ARMS, FLANGE_T_TCP, STATE_DIM, TOP_CAMERA_LINK, YamStation

pytestmark = pytest.mark.skipif(not VENDOR_URDF.exists(), reason="third_party/i2rt submodule not checked out")


@pytest.fixture(scope="module")
def station():
    return YamStation()


def reference_fk(urdf_path, q: dict[str, float], link: str) -> np.ndarray:
    """Independent FK for one link: walk from the link up to the root with scipy rotations."""
    joints = {j.find("child").get("link"): j for j in ET.parse(urdf_path).getroot().findall("joint")}
    T = np.eye(4)
    while link in joints:
        j = joints[link]
        o = j.find("origin")
        origin, motion = np.eye(4), np.eye(4)
        origin[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy").split()]).as_matrix()
        origin[:3, 3] = [float(v) for v in o.get("xyz").split()]
        if j.get("type") != "fixed":
            mimic = j.find("mimic")
            value = q[mimic.get("joint") if mimic is not None else j.get("name")]
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            axis /= np.linalg.norm(axis)
            if j.get("type") == "prismatic":
                motion[:3, 3] = axis * value
            else:
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
        T = origin @ motion @ T
        link = j.find("parent").get("link")
    return T


def random_states(n, seed=0):
    rng = np.random.default_rng(seed)
    state = rng.uniform(-1.5, 1.5, (n, STATE_DIM))
    state[:, [6, 13]] = rng.uniform(0, 1, (n, 2))
    return state


def test_rpy_is_fixed_axis_xyz():
    rpy = [0.3, -0.7, 1.9]
    np.testing.assert_allclose(rpy_matrix(rpy), Rotation.from_euler("xyz", rpy).as_matrix(), atol=1e-12)


def test_fk_matches_independent_computation(station):
    states = random_states(5)
    poses = station.link_poses(states)
    q = station.joint_values(states)
    for t in range(len(states)):
        qt = {name: values[t] for name, values in q.items()}
        for link in station.urdf.links:
            np.testing.assert_allclose(poses[link][t], reference_fk(station.urdf.path, qt, link), atol=1e-9, err_msg=link)


def test_fk_is_batched_and_rigid(station):
    poses = station.link_poses(random_states(7))
    assert set(poses) == set(station.urdf.links)
    for T in poses.values():
        assert T.shape == (7, 4, 4)
        np.testing.assert_allclose(T[:, :3, :3] @ T[:, :3, :3].transpose(0, 2, 1), np.tile(np.eye(3), (7, 1, 1)), atol=1e-9)
        np.testing.assert_allclose(T[:, 3], np.tile([0, 0, 0, 1.0], (7, 1)))


def test_station_layout_matches_the_station_readme(station):
    """Facts stated in the README next to the vendor URDF (third_party/i2rt, station/yam_station_linear_4310_d405)."""
    poses = station.link_poses(np.zeros(STATE_DIM))
    np.testing.assert_allclose(poses["right_base"][0, :3, 3], [0, -0.61, 0], atol=1e-9)
    cam = poses[TOP_CAMERA_LINK][0]
    np.testing.assert_allclose(cam[:3, 3], [-0.166, -0.305, 0.954], atol=1e-3)
    axis = cam[:3, 2]                                    # optical axis: 60 deg below horizontal, towards +x
    np.testing.assert_allclose(np.degrees(np.arcsin(-axis[2])), 60, atol=0.01)
    np.testing.assert_allclose(cam[:3, 3] - axis * cam[2, 3] / axis[2], [0.384, -0.305, 0], atol=1e-3)
    for arm in ARMS:                                     # wrist camera: 70 mm up, 77 mm ahead, canted 25 deg
        T = np.linalg.inv(poses[f"{arm}_gripper"][0]) @ poses[f"{arm}_camera"][0]
        np.testing.assert_allclose(T[:3, 3], [0, -0.07, 0.077], atol=1e-3)
        np.testing.assert_allclose(np.degrees(np.arccos(T[2, 2])), 25, atol=0.01)


def test_arms_are_identical_up_to_the_base_offset(station):
    state = random_states(1)[0]
    state[7:] = state[:7]
    poses = station.link_poses(state)
    for link in ("link3", "gripper", "tip_left", "camera"):
        d = poses[f"right_{link}"][0] @ np.linalg.inv(poses[f"left_{link}"][0])
        np.testing.assert_allclose(d[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(d[:3, 3], [0, -0.61, 0], atol=1e-9)


def test_gripper_mapping_limits(station):
    lo, hi = station.urdf.joints["left_joint7"].lower, station.urdf.joints["left_joint7"].upper
    state = np.zeros((4, STATE_DIM))
    state[:, 6] = state[:, 13] = [-0.2, 0.0, 1.0, 1.3]          # out-of-range values are clipped
    q = station.joint_values(state)
    for arm in ARMS:
        np.testing.assert_allclose(q[f"{arm}_joint7"], [lo, lo, hi, hi])
        assert f"{arm}_joint8" not in q                         # follows joint7 through the mimic tag
    assert (lo, hi) == (0.0, 0.04695)


def test_fingers_open_symmetrically_about_the_tool_centre(station):
    state = np.zeros((2, STATE_DIM))
    state[1, [6, 13]] = 1.0
    poses, tcp = station.link_poses(state), station.tcp_poses(state)
    for arm in ARMS:
        in_tcp = [np.linalg.inv(tcp[arm]) @ poses[f"{arm}_tip_{side}"] for side in ("left", "right")]
        travel = [T[1, :3, 3] - T[0, :3, 3] for T in in_tcp]
        np.testing.assert_allclose(travel[0], -travel[1], atol=1e-9)          # equal and opposite
        np.testing.assert_allclose(np.abs(travel[0]), [0, station.finger_stroke, 0], atol=1e-6)   # along the TCP y axis
        np.testing.assert_allclose(tcp[arm][0], poses[f"{arm}_gripper"][0] @ FLANGE_T_TCP)


def test_state_shape_is_checked(station):
    with pytest.raises(ValueError):
        station.joint_values(np.zeros(13))
    with pytest.raises(KeyError):
        station.urdf.fk({"no_such_joint": 0.0})


def test_meshes_load_and_pose(station):
    assert len(station.robot_links) == 2 * 10 and TOP_CAMERA_LINK not in station.robot_links
    state = random_states(1)[0]
    poses = station.link_poses(state)
    for link, mesh in station.posed_meshes(state).items():
        local = station.urdf.meshes[link]
        assert len(mesh.faces) > 500 and mesh.is_watertight
        assert 0.03 < mesh.extents.max() < 0.4                  # metres, not millimetres
        np.testing.assert_allclose(mesh.vertices[0], poses[link][0, :3, :3] @ local.vertices[0] + poses[link][0, :3, 3])
    # at rest every link of an arm sits within reach of its base
    for link, mesh in station.posed_meshes(np.zeros(STATE_DIM)).items():
        base = np.array([0, -0.61 if link.startswith("right") else 0, 0])
        assert np.linalg.norm(mesh.centroid - base) < 0.5, link


def test_mimic_joint_follows_its_source(station):
    urdf = station.urdf
    assert urdf.joints["left_joint8"].mimic == ("left_joint7", 1.0, 0.0)
    a = urdf.fk({"left_joint7": 0.03})
    b = urdf.fk({"left_joint7": 0.03, "left_joint8": 0.03})
    np.testing.assert_allclose(a["left_tip_right"], b["left_tip_right"])


def test_sim_urdf_keeps_the_vendor_kinematics_and_meshes(tmp_path, station):
    vendor = Urdf(VENDOR_URDF)
    built = Urdf(build_sim_urdf(tmp_path / "sim.urdf"))
    states = random_states(4, seed=5)
    q = station.joint_values(states)
    q.update({f"{arm}_joint8": q[f"{arm}_joint7"] for arm in ARMS})       # the vendor fingers are independent
    reference, poses = vendor.fk(q), station.link_poses(states)
    for link in vendor.links:
        np.testing.assert_allclose(poses[link], reference[link], atol=1e-12, err_msg=link)
    for link, mesh in vendor.meshes.items():
        np.testing.assert_array_equal(built.meshes[link].vertices, mesh.vertices)
    assert "/" + "home" not in built.path.read_text() and str(tmp_path) not in built.path.read_text()   # relative mesh paths


def test_sim_urdf_adds_what_the_simulator_needs(tmp_path):
    vendor = ET.parse(VENDOR_URDF).getroot()
    sim = ET.parse(build_sim_urdf(tmp_path / "sim.urdf")).getroot()
    assert not vendor.findall("link/collision") and not vendor.findall("joint/mimic")
    collisions = {l.get("name"): l.findall("collision") for l in sim.findall("link")}
    for name, found in collisions.items():
        assert len(found) == (0 if "camera" in name else 1), name
        if "tip" in name:
            assert (tmp_path / found[0].find("geometry/mesh").get("filename")).exists()
        elif found:
            assert found[0].find("geometry/mesh").get("filename") == sim.find(f"link[@name='{name}']/visual/geometry/mesh").get("filename")
    for arm in ARMS:
        assert sim.find(f"joint[@name='{arm}_joint8']/mimic").attrib == dict(joint=f"{arm}_joint7", multiplier="1", offset="0")
    assert {j.find("limit").get("effort") for j in sim.findall("joint") if j.get("type") == "revolute"} == {"40"}
    for a, b in zip(vendor.findall("link/inertial/mass"), sim.findall("link/inertial/mass")):
        assert a.attrib == b.attrib


def test_finger_hulls_face_each_other_across_the_tool_centre(station):
    poses = station.link_poses(np.zeros(STATE_DIM))                       # gripper closed
    for arm in ARMS:
        tcp = poses[f"{arm}_gripper"][0] @ FLANGE_T_TCP
        faces = []
        for side in ("left", "right"):
            hull = finger_collision(station.urdf, arm, f"{arm}_tip_{side}")
            y = (np.linalg.inv(tcp) @ poses[f"{arm}_tip_{side}"][0] @ np.c_[hull.vertices, np.ones(len(hull.vertices))].T)[1]
            faces.append(y[np.argmin(np.abs(y))])                         # the hull's face nearest the tool centre
            assert (np.sign(np.median(y)) * (y - faces[-1]) >= 0).all()   # all of it lies behind that face
            assert 0.015 < np.ptp(y) < 0.03                               # the finger frame, not the gap
        assert np.sign(faces[0]) != np.sign(faces[1]) or max(map(abs, faces)) < 2e-3      # opposite sides of the closing axis
        assert abs(faces[0] - faces[1]) < 2e-3                            # closed: the gripping faces meet
