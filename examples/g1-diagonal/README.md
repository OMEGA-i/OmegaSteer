# G1 diagonal motion reference

From this checkout install the locked environment and run the asset-free entry check:

```sh
uv sync --frozen --python 3.11
uv run --frozen python examples/g1-diagonal/generate.py --help
```

Prepare a local base with the matching G1 feature release under `datasets/bones-seed-25fps/g1` (manifest, catalog, shards and stats) and the three G1 checkpoints under `runs/g1/fsq100k_25fps`. Use the matching G1 MJCF and mesh directory. Set the following shell variables to your local paths. The example reads these assets and writes a new output directory.

```sh
uv run --frozen python examples/g1-diagonal/generate.py \
  --base "$JOYSTICK_BASE" --xml "$G1_XML" --output "$RUN_DIR/reference25"
```

The command is (0.8, 0.25) m/s in the planner frame (+X forward, +Y left). The sampler uses seed 7, an idle initial context, the forward-left primitive, and 25 Hz output. The output `custom_single.npz` contains names, timestamps, body translations and world rotations. Pass this file to the OmegaPlayground G1 diagonal example. The runtime checks the statistics, model and XML identities. Source, model and asset notices are in [RELEASE.md](../../RELEASE.md).
