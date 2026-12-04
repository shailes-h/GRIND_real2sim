#!/usr/bin/env bash
# Host environment for the Real2Worlds2Real harness: a Python 3.12 venv with the harness installed
# from the submodule, and Blender 4.5 LTS (checksum-verified). Safe to re-run.
#
#   GRIND_HOME=/path/for/envs setup/harness.sh      (default: <repo>/.local)
#
# Writes env.local.sh with the resulting paths; source it before using the harness.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOME_DIR="${GRIND_HOME:-$ROOT/.local}"
VENV="$HOME_DIR/envs/grind_r2s"
BLENDER_DIR="$HOME_DIR/tools/blender"
BLENDER_VERSION=4.5.15
R2S="$ROOT/third_party/real2worlds2real/real2sim"

command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)" >&2; exit 1; }
command -v bwrap >/dev/null || { echo "bubblewrap (bwrap) is required for Blender task execution" >&2; exit 1; }

[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
uv pip install -q --python "$VENV/bin/python" \
  -e "$R2S[vision,video,simulation,scene,fitting,texture,dev,scene-pipeline,collision-geometry]" pytest

NAME="blender-$BLENDER_VERSION-linux-x64"
if [ ! -x "$BLENDER_DIR/$NAME/blender" ]; then
  mkdir -p "$BLENDER_DIR"
  (cd "$BLENDER_DIR"
   curl -fsSL --retry 3 -O "https://download.blender.org/release/Blender4.5/$NAME.tar.xz"
   curl -fsSL --retry 3 -O "https://download.blender.org/release/Blender4.5/blender-$BLENDER_VERSION.sha256"
   grep " $NAME.tar.xz" "blender-$BLENDER_VERSION.sha256" | sha256sum -c -
   tar -xf "$NAME.tar.xz" && rm "$NAME.tar.xz")
fi
ln -sfn "$NAME" "$BLENDER_DIR/current"

cat > "$ROOT/env.local.sh" <<EOF
export GRIND_HARNESS_PYTHON="$VENV/bin/python"
export GRIND_HARNESS="$VENV/bin/real2sim-harness"
export GRIND_BLENDER="$BLENDER_DIR/current/blender"
export REAL2SIM_ISAAC_PROFILE=5.1
EOF
"$VENV/bin/real2sim-harness" doctor --blender "$BLENDER_DIR/current/blender"
