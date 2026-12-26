# Joystick

Turn a desired velocity into a whole-body motion reference for a humanoid. Joystick plans the root path and generates joint poses at 25 Hz for a whole-body controller to track.

**[Try the interactive demo](https://omega-i.github.io/Joystick/)** · [Watch the 12-second film](https://omega-i.github.io/joystick/studio.mp4) · [Read Report 05](https://omega-i.github.io/en/reports/joystick/) · [中文演示](https://omega-i.github.io/Joystick/zh/)

[![Diagonal walking in the interactive viewer, with commanded direction, generated path and root speed](docs/joystick-studio.webp)](https://omega-i.github.io/Joystick/)

Select **Start streaming**. Use WASD to move relative to the humanoid and Q/E to steer the displayed reference. The first run downloads about 225 MiB. The viewer prefers WebGPU and can run on a CPU via WebAssembly. Recorded examples work without the model.

The [GitHub Pages demo](pages/) runs G1 inference in the browser. A3 playback uses retargeted motion. The [Python-backed studio](web/) supports native streaming with server-side checkpoints.

## Reproduce the motion

[Reproduce the G1 diagonal example](examples/g1-diagonal/README.md) · [Release candidate and dependencies](RELEASE.md)

Independent embodiment-specific **G1Joystick, A3Joystick and SIH2300Joystick**.
Each trains its own MotionBricks FSQ tokenizer, Root Generator and Pose Generator
with Lightning. The consumer is a **SuperMimicKit 50 Hz tracker policy**.
There is no ProtoMotions runtime, RL algorithm, policy training, simulator rollout,
canonical-body adaptation, or shared codec requirement in this repository.

## Time and data contract

- Source retarget motion: 50 Hz. Joystick features/output: **25 FPS**.
- Training selects `state[::2]` and recomputes FK/feature velocities at 25 FPS.
- Policy references use absolute timestamps every 20 ms, linear root/hinge
  interpolation and quaternion SLERP. Velocities use seconds, never frame units.
- Joystick invocation cadence is independent of output sampling rate. Rolling
  references must retain a continuous clock and be stitched before policy sampling.
- The 64-frame window now covers 2.56 s, crop 900 frames covers 36 s. This is an
  explicit 25 FPS temporal recipe, not equivalent to a 30 FPS checkpoint.
- XML hash, ordered joints, motion hashes, feature statistics, FPS and embodiment
  are bound to artifacts. 30 FPS features and checkpoints are not valid inputs.
- Preserve the agreed source-motion train/validation mapping across all robots;
  retain SuperMimicKit test/excluded membership. Train statistics use train only.
  `--split-reference` supplies that immutable mapping; no SOMA runtime is needed.

## Recipe

Each stage stops at 100k optimizer updates, retaining 200k cosine horizon,
1k LR warmup and 20k condition curriculum. FP32, no accumulation or activation
checkpointing. Window batches: tokenizer 8192; root/pose 4096. AdamAtan2, weight
 decay 0; LR tokenizer 2e-4, root/pose 1e-4. FSQ 8 groups × 10 levels, 256D
interface. Every 1k saves last; every 5k validates and updates best by validation
loss. Pose freezes its own tokenizer; tokenizer reconstruction gate blocks
subsequent stages on failure. Official G1 weights initialize compatible layers;
optimizer/scheduler are fresh. This is initialization, not a 30 FPS resume.

## Run

```sh
uv sync --extra logging
uv run pytest -q
uv run python -m joystick.pipeline --help
```

Run the per-embodiment pipeline on one exclusive GPU. It performs source FK and
feature roundtrip checks, prepares 25 FPS features, checks full-batch capacity,
and trains tokenizer → root → pose with separate SwanLab stage runs.
Artifacts are grouped by embodiment. All source data and checkpoints stay outside Git.
MuJoCo is used for kinematic feature preparation and XML verification, not RL.
No physical stability or trained-model quality is implied by a successful smoke test.

MotionBricks is extracted from NVlabs GR00T-WholeBodyControl commit
`b042411fae38ee4d1af9aac82a37a1f8d14d6dd0`; provenance and upstream licenses are retained.

## Training, evaluation and logging

Current scope is **Pose Tokenizer → Root Generator → Pose Generator**.
The [Motion Studio web app](web/README.md) previews source motions, displays training status and runs CPU generation with the trained robot checkpoints. The stage keys are `tokenizer`, `root` and `pose`; FSQ is the only quantizer.

All four embodiments share one environment and training implementation. Each
has its own XML, feature statistics, tokenizer, generator weights, run directory
and SwanLab stage IDs. `python -m joystick.fleet --help` describes the four-GPU
launcher; individual pipelines can be run with `python -m joystick.pipeline`.

Local logs are durable `scalars.jsonl`, Lightning CSV, `audit.json`,
`throughput.json`, and final `evaluation.json`. SwanLab publishes these scalar
records to the workspace selected by `SWANLAB_WORKSPACE` (project `Joystick`), using separate robot/stage experiment names.
The resume receipt preserves the cloud ID and file cursor. Credentials are only
read from `--key-file`, never committed. A cloud sync failure fails the pipeline
instead of silently discarding logs.

Training validation runs every 5k updates, saves `best.ckpt` by validation loss,
and evaluates once more at the stopping point. Tokenizer metrics include
root-relative MPJPE, FK loss, FSQ head utilization/perplexity and geometry loss.
Root reports local/global reconstruction and length-classification losses;
Pose reports token cross-entropy. These are objective metrics, not proof of
physical execution quality.

Read-only checkpoint evaluation (all three stages, best or last):

```sh
uv run python -m joystick.evaluate \
  --checkpoint ./artifacts/g1/fsq100k_25fps/root/best.ckpt \
  --features ./artifacts/g1/full_features --xml /assets/g1/robot.xml \
  --output /evaluations/g1/root-best-middle --position middle
```

For Pose, additionally supply `--tokenizer` pointing to its exact frozen
checkpoint. Full validation is the default; `--max-batches` marks a partial
report. Use `--position start`, `middle` and `end` to inspect long-clip coverage.
Compare checkpoints with identical seed, batch size, position and data manifest.
Evaluation keeps the checkpoint's curriculum age, verifies dataset/XML/stats/
tokenizer hashes, and never writes into the training run. Its stochastic
training-objective protocol is distinct from free-running generation and tracker
evaluation, which are outside this implementation phase.
