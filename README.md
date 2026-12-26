# Joystick

Joystick turns velocity commands into 25 Hz whole-body motion references for humanoids. A root generator plans the path, and a pose generator predicts how the body moves along it.

**[Try the live demo](https://omega-i.github.io/Joystick/)** · [中文演示](https://omega-i.github.io/Joystick/zh/) · [Report 05](https://omega-i.github.io/en/reports/joystick/) · [G1 checkpoints](https://github.com/OMEGA-i/Joystick/releases/tag/g1-webgpu-v1)

[![Joystick streaming G1 motion in the browser](docs/joystick-studio.webp)](https://omega-i.github.io/Joystick/)

Select **Start streaming**. Use **W/S** to move forward or backward, **A/D** to sidestep and **Q/E** to turn the displayed reference. Directions follow the humanoid.

G1 inference runs locally with WebGPU or CPU via WebAssembly. The first run downloads about 225 MiB. Recorded examples, including retargeted A3 playback, work without the model.

## Development

- [Browser demo](pages/) · Build and deploy the ONNX viewer.
- [Python studio](web/) · Stream motion from server-side checkpoints.
- [Training and evaluation](docs/training.md) · Prepare data, train the three modules and evaluate checkpoints.
- [Release notes and licenses](RELEASE.md) · Check model provenance and asset requirements.
