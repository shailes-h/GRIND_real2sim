"""Environment sources under scenes/: every script compiles and its inputs are present."""
import json
import py_compile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = sorted((ROOT / "scenes").glob("*/*/environment"))


def test_environments_exist():
    assert ENVIRONMENTS, "no environment sources under scenes/"


@pytest.mark.parametrize("env", ENVIRONMENTS, ids=lambda p: p.parent.name)
def test_environment_sources(env, tmp_path):
    assert (env / "build_scene.py").is_file()
    for script in env.rglob("*.py"):
        py_compile.compile(str(script), cfile=str(tmp_path / (script.stem + ".pyc")), doraise=True)
    for params in env.rglob("*.json"):
        json.loads(params.read_text())
    for texture in env.rglob("textures/*"):
        assert texture.stat().st_size > 0
