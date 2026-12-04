#!/usr/bin/env bash
# Simulator runtime for the harness physics checks: Isaac Sim 5.1 with Isaac Lab 2.3 (Python 3.11). Safe to re-run.
# Run setup/harness.sh first. Review renders use an existing Isaac Sim 6 environment, named by GRIND_ISAACSIM6_PYTHON,
# because the 5.1 RTX renderer does not start on every GPU/driver (see grind/adapters/isaaclab_root/isaaclab.sh).
#
#   GRIND_HOME=/path/for/envs GRIND_ISAACSIM6_PYTHON=/path/to/isaacsim6/bin/python setup/isaac.sh
#
# Appends the resulting paths to env.local.sh. Installing accepts the NVIDIA Omniverse licence terms.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOME_DIR="${GRIND_HOME:-$ROOT/.local}"
ENV="$HOME_DIR/envs/isaac51"
LAB="$HOME_DIR/tools/IsaacLab-2.3"
: "${GRIND_ISAACSIM6_PYTHON:?python of an Isaac Sim 6 environment (used for review renders)}"
[ -f "$ROOT/env.local.sh" ] || { echo "run setup/harness.sh first" >&2; exit 1; }
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-900}"
NVIDIA=(--extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match)

[ -x "$ENV/bin/python" ] || uv venv -q --seed --python 3.11 "$ENV"
PY="$ENV/bin/python"
uv pip install -q --python "$PY" torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -q --python "$PY" "isaacsim[all,extscache]==5.1.0" "${NVIDIA[@]}"
[ -d "$LAB" ] || git clone -q --depth 1 -b v2.3.0 https://github.com/isaac-sim/IsaacLab.git "$LAB"
# Isaac Lab's own installer picks an active conda interpreter over this venv, so install its packages directly.
uv pip install -q --python "$PY" "setuptools<81" wheel h5py
uv pip install -q --python "$PY" --no-build-isolation flatdict==4.0.1
for package in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic; do
  uv pip install -q --python "$PY" --no-build-isolation -e "$LAB/source/$package" "${NVIDIA[@]}"
done

sed -i '/# isaac$/d' "$ROOT/env.local.sh"
cat >> "$ROOT/env.local.sh" <<EOF
unset CONDA_PREFIX CONDA_DEFAULT_ENV  # isaac
export PATH="$ENV/bin:\$PATH"  # isaac
export GRIND_ISAACLAB_ROOT="$LAB"  # isaac
export GRIND_ISAACSIM6_PYTHON="$GRIND_ISAACSIM6_PYTHON"  # isaac
export REAL2SIM_SIM_RUNTIME=local  # isaac
export REAL2SIM_PHYSICS_DEVICE=cpu  # isaac: CPU PhysX, so thin objects can request CCD
export REAL2SIM_ISAACLAB_ROOT="$ROOT/grind/adapters/isaaclab_root"  # isaac
export OMNI_KIT_ACCEPT_EULA=YES TERM="\${TERM:-xterm}"  # isaac
EOF
source "$ROOT/env.local.sh"
"$ROOT/third_party/real2worlds2real/real2sim/scripts/run_isaac_sim51.sh" \
  /workspace/real2sim_harness/scripts/isaac_physx_smoke.py --viz none --device cuda:0 >/dev/null
echo "Isaac Sim 5.1 PhysX smoke test passed"
