# Ω-Steer

When working inside OmegaWS, read the shared instructions in ../AGENTS.md before editing. From the workspace root run node .workspace/ws.mjs status, then follow its begin/end protocol for OmegaSteer. Keep temporary files in the assigned task directory.

- Local edits, tests, commit/push; remote pull and execution only.
- Scope: independent G1/A3/H2/SIH2300 25 FPS Ω-Steer generators for Ω-Tracker 50 Hz policies.
- Do not add ProtoMotions, RL, tracker-training, shared-codec dependencies.
- Keep raw retarget data immutable. Reject FPS/XML/statistics mismatches.
- Run `uv run pytest -q` before deployment; GPU capacity and reconstruction gates
  precede production training. Do not claim physical acceptance from loss alone.
- Maintain the offline report film under pages/tools/steer/studio/. Reuse Pages dependencies, robot assets and pinned release checksums. Keep temporary renders in the assigned task folder and production renders in ignored pages/outputs/studio/. Do not commit model downloads or Python environments.
