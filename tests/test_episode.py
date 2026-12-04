"""Extraction test. Needs the local dataset copy; skipped without it."""
import pytest

from grind.data.episode import Episode, extract_episode
from grind.data.index import DEFAULT_ROOT, load_index

UID = "bimanual-yam/000826"
pytestmark = pytest.mark.skipif(not (DEFAULT_ROOT / "open-track").exists(), reason="dataset not present")


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    df = load_index(robots=("bimanual-yam",)).set_index("uid", drop=False)
    return Episode(extract_episode(df.loc[UID], tmp_path_factory.mktemp("ep")))


def test_trajectory_matches_metadata(episode):
    n = episode.meta["n_frames"]
    assert n > 0 and len(episode) == n == len(episode.action)
    assert episode.state.shape[1] == 14  # two arms: 6 joints + gripper each
    assert episode.meta["success"] and episode.meta["partial_success"] == 1.0


def test_each_video_has_one_frame_per_step(episode):
    import av
    assert set(episode.meta["cameras"]) == {"head_image", "left_image", "right_image"}
    for cam in episode.meta["cameras"]:
        with av.open(str(episode.video(cam))) as c:
            assert sum(1 for _ in c.decode(video=0)) == len(episode)
    first, last = episode.frames("head_image", [0, len(episode) - 1])
    assert first.shape == last.shape and first.ndim == 3
