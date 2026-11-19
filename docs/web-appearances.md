# SIH2300 display appearances

The Web App offers SIH2300 (MJCF), UE4 and UE5 for the same SIH2300 motion.
Appearance selection never changes model input/output, positions, heading, speed
metrics or playback time. Other embodiments use their native MJCF appearance.

`tools/export_web_skins.py` publishes standalone assets from OmegaPlayground's
checksummed `artifacts/skins/soma23/{ue4_mannequin,ue5_manny}` bundles. It uses
OmegaPlayground's authored-bind calibration at export time and records the mapper
and skin hashes. OmegaPlayground is not a serving/runtime dependency. Export
against the exact current SIH2300 XML; mismatched motion XML hashes are rejected.

The browser evaluates the calibrated hierarchy with the physical-to-authored rest
frame correction, retains all eight UE5 weights, and matches physical sole height
with one display-only vertical translation. Authored character proportions are
preserved; this does not establish collision/physics alignment.

Example (local workstation):

```sh
uv run python tools/export_web_skins.py --playground ../OmegaPlayground \
  --xml /path/to/current/sih2300/robot.xml --output /path/to/web_assets
```

Export into the existing published asset directory to preserve its library. Deploy
asset files first, then publish the merged library atomically. Source motion preview
and generated motion share the same appearance path; changing appearance does not
bypass model readiness requirements.
