"""Generate the 60-frame G1 diagonal reference used in the paired Playground example."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Local Joystick asset layout")
    parser.add_argument("--xml", required=True, type=Path, help="G1 robot.xml beside meshes/")
    parser.add_argument("--output", required=True, type=Path, help="New directory for generated files")
    args = parser.parse_args()
    base = args.base.resolve()
    xml = args.xml.resolve()
    features = base / "datasets/bones-seed-25fps/g1"
    checkpoints = base / "runs/g1/fsq100k_25fps"
    required = [
        xml, features / "manifest.json", features / "stats/mean.npy", features / "stats/std.npy",
        checkpoints / "tokenizer/last.ckpt", checkpoints / "root/best.ckpt", checkpoints / "pose/best.ckpt",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Missing local assets:\n" + "\n".join(missing))
    if args.output.exists():
        parser.error("Choose a new --output directory")
    subprocess.run([
        sys.executable, "tools/offline_generation.py", "--robot", "g1", "--base", str(base),
        "--xml", str(xml), "--output", str(args.output.resolve()), "--device", "cpu",
        "--condition-mode", "sonic", "--category", "walk_forward_left_medium",
        "--command", "0.8", "0.25", "--initial-source-id", "230313/idle_loop_001__A267.bvh",
        "--single-only", "--export-tracker-reference",
    ], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
