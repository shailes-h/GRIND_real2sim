"""The launcher stand-in sends the harness review render to Isaac Sim 6. Skipped until setup/isaac.sh has run."""
import json
import os
import subprocess
from pathlib import Path

import pytest

SHIM = Path(__file__).resolve().parents[1] / "grind/adapters/isaaclab_root/isaaclab.sh"
R2S_SRC = Path(__file__).resolve().parents[1] / "third_party/real2worlds2real/real2sim/src"
pytestmark = pytest.mark.skipif(not os.environ.get("GRIND_ISAACSIM6_PYTHON"), reason="source env.local.sh after setup/isaac.sh")

CUBE = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Xform "Asset"
    {
        def Cube "box"
        {
            double size = 0.1
            color3f[] primvars:displayColor = [(0.8, 0.2, 0.1)]
            double3 xformOp:translate = (0, 0, 0.05)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }
}
"""


def test_review_render_writes_three_views_and_report(tmp_path):
    usd = tmp_path / "cube.usda"
    usd.write_text(CUBE)
    out = tmp_path / "views"
    env = dict(os.environ, PYTHONPATH=str(R2S_SRC))
    subprocess.run([str(SHIM), "-p", "/any/scripts/render_usd_asset.py", str(usd), "--output", str(out),
                    "--resolution", "128", "--viz", "none", "--device", "cuda:0"], check=True, env=env, capture_output=True)
    report = json.loads((out / "render_report.json").read_text())
    assert report["ok"] and report["focus_prim"].endswith("/Asset")
    assert [v["view"] for v in report["views"]] == ["front", "side", "top"]
    assert all((out / v["file"]).is_file() and v["pixel_std"] > 2 for v in report["views"])


def test_review_render_fails_loudly_on_a_bad_file(tmp_path):
    bad = tmp_path / "bad.usda"
    bad.write_text("not usd")
    run = subprocess.run([str(SHIM), "-p", "/any/scripts/render_usd_asset.py", str(bad), "--output", str(tmp_path / "v")],
                         env=dict(os.environ, PYTHONPATH=str(R2S_SRC)), capture_output=True)
    assert run.returncode != 0
