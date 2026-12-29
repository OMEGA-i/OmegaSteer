# Ω-Steer

Ω-Steer turns velocity commands into 25 Hz whole-body motion references for humanoids. A root generator plans the path, and a pose generator predicts how the body moves along it.

**[Try the live demo](https://omega-i.github.io/OmegaSteer/)** · [中文演示](https://omega-i.github.io/OmegaSteer/zh/) · [Report 05](https://omega-i.github.io/en/reports/omega-steer/) · [G1 checkpoints](https://github.com/OMEGA-i/OmegaSteer/releases/tag/g1-webgpu-v1)

[![Ω-Steer streaming G1 motion in the browser](docs/steer-studio.webp)](https://omega-i.github.io/OmegaSteer/)

Select **Start streaming**. Use **W/S** to move forward or backward, **A/D** to sidestep and **Q/E** to turn the displayed reference. Directions follow the humanoid.

G1 inference runs locally with WebGPU or CPU via WebAssembly. The first run downloads about 225 MiB. Recorded examples, including retargeted A3 playback, work without the model.

## OMEGA software stack

SeMoCo and [Ω-Steer](https://github.com/OMEGA-i/OmegaSteer) generate whole-body motion from different inputs. SeMoCo uses semantic descriptions, while Ω-Steer follows live velocity commands. [Ω-Tracker](https://github.com/OMEGA-i/OmegaTracker) tracks motion references under physical constraints. [Ω-Playground](https://github.com/OMEGA-i/OmegaPlayground) simulates the interaction and records the resulting observations.

## Development

- [Studio film](pages/tools/steer/studio/) · Render the report film from five motion samples.

- [Browser demo](pages/) · Build and deploy the ONNX viewer.
- [Python studio](web/) · Stream motion from server-side checkpoints.
- [Training and evaluation](docs/training.md) · Prepare data, train the three modules and evaluate checkpoints.
- [Release notes and licenses](RELEASE.md) · Check model provenance and asset requirements.
