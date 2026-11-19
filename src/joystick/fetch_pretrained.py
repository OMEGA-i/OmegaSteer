"""Fetch official checkpoint assets from the pinned source, verifying LFS hashes."""

import argparse
import urllib.request
from pathlib import Path

from .pretrained import CHECKPOINT_SHA256
from .selection import sha256
from .source import UPSTREAM_COMMIT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=tuple(CHECKPOINT_SHA256))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for stage, digest in CHECKPOINT_SHA256.items():
        if a.stage is not None and stage != a.stage:
            continue
        destination = a.output / f"{stage}.ckpt"
        if destination.exists():
            if sha256(destination) != digest:
                raise ValueError(f"Existing checkpoint hash mismatch: {destination}")
            continue
        source_stage = "vqvae" if stage == "tokenizer" else stage  # External upstream asset name only.
        url = (
            f"https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/{UPSTREAM_COMMIT}/"
            f"motionbricks/out/motionbricks_{source_stage}/version_1/checkpoints/model-step%3D2000000.ckpt"
        )
        partial = destination.with_suffix(".partial")
        print(f"Downloading official {stage}", flush=True)
        urllib.request.urlretrieve(url, partial)
        if sha256(partial) != digest:
            raise ValueError(f"Downloaded checkpoint hash mismatch: {stage}")
        partial.replace(destination)
        print(f"Verified {stage}: {digest}", flush=True)


if __name__ == "__main__":
    main()
