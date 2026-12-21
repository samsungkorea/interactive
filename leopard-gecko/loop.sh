#!/bin/sh
# build, render through the photo camera, fold the colour error back in
set -e
cd "$(dirname "$0")"
python3 build_gecko.py | grep -E "fit 1[0-3]|IoU|wrote|spots"
cp leopard_gecko.glb renders/camera.json ${RENDER_DIR:?set RENDER_DIR to a folder with three, shot2.js and photo_cam.html}/
(cd ${RENDER_DIR:?set RENDER_DIR to a folder with three, shot2.js and photo_cam.html} && node shot2.js)
cp ${RENDER_DIR:?set RENDER_DIR to a folder with three, shot2.js and photo_cam.html}/cam_render.png renders/cam_render.png
python3 color_loop.py renders/cam_render.png
