"""Run a command once a GPU slot is free: keeps concurrent agents from starting more Blender renders and Isaac
checks than the GPUs hold.

    python -m grind.pipeline.gate -- $GRIND_HARNESS task call <run> <operation> --request <file>

Slots are lock files under GRIND_GPU_GATE (default runs/pipeline/gate): GRIND_GPU_SLOTS (default 1) per GPU in
GRIND_GPUS (default "0").  A slot is only taken while the machine has GRIND_GATE_FREE_GB (default 16) of memory
available, so concurrent Blender renders and Isaac checks cannot run it out of memory.  The pipeline's own Isaac
steps (replay, render) go through the same gate, so at most one heavy process per slot runs at any time.  The command runs with CUDA_VISIBLE_DEVICES set to the GPU of the slot it holds, and the
slot is released when it exits (also when it is killed).  Exit code is the command's.
"""
from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from ..scene.spec import ROOT
from .schedule import available_gb

POLL_S = 0.5


def settings() -> tuple[Path, list[str], int]:
    folder = Path(os.environ.get("GRIND_GPU_GATE", ROOT / "runs/pipeline/gate"))
    gpus = [g for g in os.environ.get("GRIND_GPUS", "0").split(",") if g]
    return folder, gpus, int(os.environ.get("GRIND_GPU_SLOTS", "1"))


@contextmanager
def slot(folder: Path, gpus: list[str], per_gpu: int, poll_s: float = POLL_S, free_gb: float = 0.0,
         available=available_gb):
    """Hold one free slot (GPUs taken in turn) until the block ends; yields its GPU.  Waits while less than
    `free_gb` of memory is available."""
    folder.mkdir(parents=True, exist_ok=True)
    order = [(g, i) for i in range(per_gpu) for g in gpus]      # spread over the GPUs first
    while True:
        if available() < free_gb:
            time.sleep(poll_s)
            continue
        for gpu, i in order:
            handle = open(folder / f"gpu{gpu}.{i}.lock", "w")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            try:
                yield gpu
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()
            return
        time.sleep(poll_s)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    with slot(*settings(), free_gb=float(os.environ.get("GRIND_GATE_FREE_GB", "16"))) as gpu:
        return subprocess.run(argv, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
