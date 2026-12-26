# Ω-Steer releases

This source snapshot starts from `4664a0d0cdf9bc9aa59b5092375d4701f63416ee`. The separately developed G1 research checkout used for the website motion samples is `ee28815ed2d0a9580f60c4e382f2559f9786602b`. The research checkout additionally contains latent-planning experiments and changes to the primitive bank, conditioning, representation and inference implementation. Identical commands need not produce byte-identical outputs across these checkouts.

[G1 checkpoints](https://github.com/OMEGA-i/OmegaSteer/releases/tag/g1-webgpu-v1) and the [browser ONNX model](https://github.com/OMEGA-i/OmegaSteer/releases/tag/g1-webgpu-mixed-v1) are separate release assets. [Offline reference generation](pages/tools/joystick/README.md#reproduce-the-reference) requires matching training features, robot XML and checkpoints. The [browser viewer](pages/) includes display meshes and recorded samples. The optional SwanLab training integration accepts an explicit workspace through `SWANLAB_WORKSPACE`.

## Source and dependency notices

- MotionBricks derives from NVIDIA GR00T-WholeBodyControl at [b042411](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/b042411fae38ee4d1af9aac82a37a1f8d14d6dd0). The included [upstream notice](src/motionbricks/LICENSE) distinguishes source code and checkpoint terms. The local snapshot includes adapter and tokenizer changes. [provenance.json](provenance.json) is the upstream extraction record, including historical filenames.
- The rotation normalization function is extracted from [NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions/blob/13de0cccd06f53ce5c9cf9ec7d1932c7da73610f/protomotions/utils/rotations.py). Its NVIDIA copyright and Apache-2.0 identifier are retained. OMEGA maintains the 25 FPS planner and MotionBricks integration in this repository. Grouped FSQ uses the declared vector-quantize-pytorch dependency directly.
- Team-authored source is licensed under Apache-2.0. Upstream components retain their own terms. The upstream notice applies to its own material. The G1 assets, training features, sample outputs and derived weights require separate review before distribution.
