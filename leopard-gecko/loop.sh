#!/bin/sh
# build, render through the photo camera in the photo pose, fold the per-pixel colour error back in
set -e
cd "$(dirname "$0")"
: "${RENDER_DIR:?set RENDER_DIR to a folder with three, shot2.js and photo_cam.html}"
python3 rig_gecko.py | grep -E "IoU|wrote"
cp leopard_gecko.glb renders/camera.json "$RENDER_DIR"/
(cd "$RENDER_DIR" && node shot2.js)
cp "$RENDER_DIR"/cam_render.png renders/cam_render.png
python3 match_loop.py renders/cam_render.png "$@"
