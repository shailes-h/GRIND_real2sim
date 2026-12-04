#!/bin/bash
# Rebuild the 004248 environment from the episode, calibration and layout. Run from the repository root.
set -euo pipefail
source env.local.sh
S=scenes/bimanual-yam/004248/environment
O=runs/scenes/bimanual-yam-004248/environment
export PYTHONPATH=.
$GRIND_HARNESS_PYTHON $S/background.py            # head background without robot / objects
$GRIND_HARNESS_PYTHON $S/texture.py               # desk_top.png
$GRIND_HARNESS_PYTHON $S/plates.py                # wall plate faces
$GRIND_HARNESS_PYTHON $S/comparison_assets.py     # posed robot + cameras for the comparison views
$GRIND_BLENDER -b --python $S/build_scene.py -- --textures $O/textures --usd $O/environment.usda --blend $O/environment.blend \
    --compare $O/work/compare.json --renders $O/renders_blender --samples 192
$GRIND_BLENDER -b --python $S/build_scene.py -- --textures $O/textures --compare $O/work/compare.json --renders $O/work/flat \
    --views head_0000 --no-robot --flat-desk --samples 96
$GRIND_HARNESS_PYTHON $S/head_shading.py $O/work/flat/head_0000.png
$GRIND_HARNESS_PYTHON $S/compare.py $O/renders_blender $O/compare_blender
OMNI_KIT_ACCEPT_EULA=YES $GRIND_ISAACSIM6_PYTHON $S/isaac_check.py $O/environment.usda --compare $O/work/compare.json \
    --output $O/renders_isaac
$GRIND_HARNESS_PYTHON $S/compare.py $O/renders_isaac $O/compare_isaac
