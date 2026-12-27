# Ω-Steer Motion Studio

SuperMimicKit-inspired light 3D viewport, glass controls and playback dock.
Four embodiments, source motion library, 25 FPS playback/scrubbing, world-frame
root velocity plots, metric grid and read-only per-stage SwanLab status.

```sh
cd web && npm ci && npm run build && cd ..
uv run python -m omega_steer.web_export --robot g1 --xml /assets/g1/robot.xml \
  --motion ./data/motion.npz --output ./artifacts/web --label 'Walking'
uv run python -m omega_steer.web_server --assets ./artifacts/web --runs ./artifacts/runs --auth-file ./web-auth.json
```

Open http://127.0.0.1:8790 . Remote use: SSH forward port 8790; place behind an
authenticated TLS reverse proxy for public access. The service binds loopback
by default. It serves only built web files, explicitly published motions, and
an allowlisted read-only training summary. Authenticated generation runs use a CPU inference worker. Source export uses named joints and MuJoCo XML FK at 25 FPS, checks source
and XML hashes, and caps previews to 16 seconds. Run exports sequentially when
sharing a library. Playback stops at the end rather than teleporting in a loop.

**Current capability:** source playback, training status and command-conditioned generation
for completed G1, A3 and SIH2300 runs. The generate button submits vx/vy to
`/api/generate`. One CPU worker at a time loads root/pose best checkpoints and
the tokenizer bound to pose, validates the feature/XML contract, and generates
one 25 FPS kinematic segment using SONIC primitive conditions at a 64-frame horizon.
The runs directory must be the deployed Ω-Steer artifact tree with prepared
features and the matching XML paths in its preparation receipts.

The default view uses the authoritative XML visual mesh/materials (G1/A3) or XML physical geoms where no separate visual layer exists (SIH2300). Compiled MuJoCo mesh coordinates and geom transforms are preserved; every body follows FK translation and quaternion SLERP. Robot appearance is always enabled; no skeleton-display option is exposed. Binary meshes are shared per robot and gzip-compressed in transit.
World vx/vy are derived from root positions in seconds; the command controls do
not modify source data. Source-frame offsets can be supplied with `--start`.

Browser dependencies are locally bundled; no CDN calls. `npm ci` uses the lock.

All pages, API responses and motion/mesh assets require HTTP Basic authentication.
Supply a mode-0600 JSON file with `username` and `password` outside served folders.
Credentials are never included in the frontend or repository. Use the public HTTPS
URL; successful responses are private/no-store to avoid shared-cache exposure.

SIH2300 previews use the canonical +X forward, +Y left, +Z up frame. The viewer checks
the XML and coordinate contract before showing source or generated motions.
