# Ω-Steer studio film

This offline renderer makes the five-command report film. The adjacent film.mjs records the interactive viewer separately. The studio uses the Pages dependencies and public/steer/g1.glb. Its clips.json contains the original five full-precision motion samples rounded by generate.py. No model download is needed for rendering.

From the OmegaSteer repository with the Pages dependencies installed, run:

~~~sh
node pages/tools/steer/studio/render.mjs
node pages/tools/steer/studio/render.mjs --movie
~~~

The first command produces five JPEG previews. The second renders a silent 1920×1080 H.264 film at 30 fps for 12 seconds. Each run creates a unique directory under ignored pages/outputs/studio. Set FILM_OUTPUT to your task directory for temporary work. Use FFMPEG for the encoder path, INTER_FONT for an optional Inter WOFF2 font and BROWSER_CHANNEL to select a Playwright browser. Windows defaults to Edge. Linux needs Playwright Chromium or an installed channel. Keep generated movies out of the source tree. Updating the website is a separate delivery step.

## Optional regeneration with CPU inference

Run from OmegaSteer under WSL with a fresh task directory in TASK_DIR (absolute path). The generator checks both assets against ../browser.sha256 and checks joint order before inference.

~~~sh
gh release download g1-webgpu-mixed-v1 --repo OMEGA-i/OmegaSteer --pattern steer.onnx.gz --pattern signature.json --dir "${TASK_DIR:?}"
uv run --no-project --python 3.13 --with numpy==2.4.6 --with onnxruntime==1.32.0 pages/tools/steer/studio/generate.py "$TASK_DIR" "$TASK_DIR/rebuilt.json"
~~~

Alternatively download the two files from [the pinned release](https://github.com/OMEGA-i/OmegaSteer/releases/tag/g1-webgpu-mixed-v1). Compare all five clips before replacing clips.json. Small numerical differences across runtimes are possible.
