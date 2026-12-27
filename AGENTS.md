# Ω-Steer
- Local edits, tests, commit/push; remote pull and execution only.
- Scope: independent G1/A3/H2/SIH2300 25 FPS Ω-Steer generators for Ω-Tracker 50 Hz policies.
- Do not add ProtoMotions, RL, tracker-training, shared-codec dependencies.
- Keep raw retarget data immutable. Reject FPS/XML/statistics mismatches.
- Run `uv run pytest -q` before deployment; GPU capacity and reconstruction gates
  precede production training. Do not claim physical acceptance from loss alone.
