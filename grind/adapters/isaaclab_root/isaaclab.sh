#!/usr/bin/env bash
# Stand-in Isaac Lab root for the Real2Worlds2Real launcher (REAL2SIM_ISAACLAB_ROOT, local runtime).
# Physics scripts go to the real Isaac Lab 2.3 / Isaac Sim 5.1 install; the RTX review render goes to
# Isaac Sim 6, because the 5.1 renderer does not start on every GPU/driver.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${GRIND_ISAACLAB_ROOT:?real Isaac Lab 2.3 checkout}" "${GRIND_ISAACSIM6_PYTHON:?python of an Isaac Sim 6 environment}"
if [[ "${1:-}" == -p && "$(basename "${2:-}")" == render_usd_asset.py ]]; then
  exec env -u VIRTUAL_ENV OMNI_KIT_ACCEPT_EULA=YES "$GRIND_ISAACSIM6_PYTHON" "$HERE/../render_usd_asset.py" "${@:3}"
fi
cd "$GRIND_ISAACLAB_ROOT"
exec ./isaaclab.sh "$@"
