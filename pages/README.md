# Ω-Steer on GitHub Pages

[English](https://omega-i.github.io/OmegaSteer/) · [中文](https://omega-i.github.io/OmegaSteer/zh/) · [Report 05](https://omega-i.github.io/en/reports/omega-steer/)

The static viewer uses ONNX Runtime Web and Three.js. The Python GPU service in ../web remains independent. Use Node 24 and Python 3.12. From this directory run the following commands to reproduce the Pages build.

```sh
npm ci
npm test
npm run build
d=dist/models/joystick-mixed-v1
gh release download g1-webgpu-mixed-v1 -R OMEGA-i/OmegaSteer -p signature.json -p joystick.onnx.gz -D "$d"
(cd "$d" && sha256sum -c ../../../tools/joystick/browser.sha256)
python -m pip install onnx==1.24.0
python tools/joystick/stream_graph.py "$d"
python tools/joystick/stage.py "$d"
npm run preview
```

The two staging scripts consume copies of the release assets. Run them again after a fresh build. The workflow runs on pushes to main touching pages or its workflow, and can also be dispatched manually.

The first request downloads about 225 MiB. The browser keeps four frames of G1 model history, blends overlapping predictions and adapts the release interval to device speed. WASD controls translation relative to the displayed heading. Q/E rotates the reference at display time. The released graph does not predict yaw. A3 uses retargeted playback only. Geometry licenses and sources are in public/joystick.
