"""Find a task's environment: `grind.tasks.<name>.env` defines `ENV` (a `grind.rl.env.TaskEnv`), `make_cfg` and
`OBSERVATIONS` (one step of the teacher's observation) and `SUCCESS_LEVEL` (the reward level of success)."""
from __future__ import annotations

import importlib


def load(name: str):
    module = importlib.import_module(f"grind.tasks.{name}.env")
    for attr in ("ENV", "make_cfg", "OBSERVATIONS", "SUCCESS_LEVEL"):
        assert hasattr(module, attr), f"grind.tasks.{name}.env must define {attr} (see grind/tasks/README.md)"
    return module


def finish(app, ok: bool = True):
    """End an Isaac script with its verdict as the exit status.  `SimulationApp.close()` ends the process with
    status 0 whatever follows it, so a failing check exits without closing the app (the OS frees the GPU)."""
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    if not ok:
        os._exit(1)
    app.close()
