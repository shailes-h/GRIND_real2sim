"""The Real2Worlds2Real harness is installed and can run Blender tasks. Skipped until setup/harness.sh has run."""
import json
import os
import subprocess

import pytest

HARNESS, BLENDER = os.environ.get("GRIND_HARNESS"), os.environ.get("GRIND_BLENDER")
pytestmark = pytest.mark.skipif(not (HARNESS and BLENDER), reason="source env.local.sh after setup/harness.sh")


def test_doctor_reports_blender_and_task_execution_ready():
    out = subprocess.run([HARNESS, "doctor", "--blender", BLENDER], check=True, capture_output=True, text=True).stdout
    report = json.loads(out[out.index("{"):])
    assert report["blender_ready"] and report["task_execution_ready"]
    assert "4.5" in subprocess.run([BLENDER, "--version"], capture_output=True, text=True).stdout
