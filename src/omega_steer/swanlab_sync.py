"""Publish durable Ω-Steer scalar events from an isolated SwanLab environment."""

import argparse
import hashlib
import uuid
import json
import os
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--workspace", default=os.environ.get("SWANLAB_WORKSPACE"))
    p.add_argument("--project", default="OmegaSteer")
    p.add_argument(
        "--unlimited", action="store_true", help="No 25-hour timeout for long training"
    )
    a = p.parse_args()
    if not a.workspace:
        p.error("Set SWANLAB_WORKSPACE or pass --workspace for online logging")
    import swanlab

    if not swanlab.login(api_key=a.key_file.read_text().strip(), save=False):
        raise RuntimeError("SwanLab authentication failed")
    deadline = float("inf") if a.unlimited else time.monotonic() + 90000
    while not (a.run / "audit.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Training audit never appeared")
        time.sleep(2)
    audit = json.loads((a.run / "audit.json").read_text())
    receipt_path = a.run / "swanlab_sync.json"
    previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    run_id = (
        previous.get("run_id")
        or uuid.uuid4().hex[:21]
    )
    display_stage = "PoseTokenizer-FSQ" if audit["stage"] == "tokenizer" else audit["stage"].title() + "Generator"
    swanlab.init(
        project=a.project,
        workspace=a.workspace,
        experiment_name=f"{audit.get('embodiment', 'omega_steer').upper()}-{display_stage}-{a.run.parent.name}",
        config=audit,
        id=run_id,
        resume="allow",
        mode="online",
        logdir=str(a.run / "swanlog"),
        tags=[
            audit.get("embodiment", "omega_steer").upper(),
            display_stage,
            "FSQ",
            "diagnostic" if audit["diagnostic"] else "formal",
        ],
        settings=swanlab.Settings(
            interactive=False,
            probe={
                "hardware": False,
                "runtime": False,
                "requirements": False,
                "git": False,
                "monitor": False,
                "conda": False,
            },
        ),
    )
    receipt = {
        "run_id": run_id,
        "state": "syncing",
        "last_step": previous.get("last_step", -1),
        "events": previous.get("events", 0),
        "offset": previous.get("offset", 0),
        "url": f"https://swanlab.cn/@{a.workspace}/{a.project}/runs/{run_id}",
    }

    def save():
        tmp = a.run / "swanlab_sync.tmp"
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp.replace(a.run / "swanlab_sync.json")

    save()
    offset = receipt["offset"]
    try:
        while True:
            events = a.run / "scalars.jsonl"
            if events.exists():
                with events.open() as stream:
                    stream.seek(offset)
                    while True:
                        line = stream.readline()
                        if not line.endswith("\n"):
                            break
                        record = json.loads(line)
                        swanlab.log(record["metrics"], step=record["step"])
                        receipt["last_step"] = record["step"]
                        receipt["events"] += 1
                        offset = stream.tell()
                        receipt["offset"] = offset
            save()
            if (a.run / "failed.json").exists():
                raise RuntimeError("Training failed; durable metrics retained")
            if (a.run / "completed.json").exists():
                break
            if time.monotonic() > deadline:
                raise TimeoutError("SwanLab follower exceeded 25-hour budget")
            time.sleep(5)
        swanlab.finish()
        receipt["state"] = "complete"
        receipt["scalars_sha256"] = hashlib.sha256(events.read_bytes()).hexdigest()
        save()
    except Exception:
        swanlab.finish(state="crashed")
        receipt["state"] = "failed"
        save()
        raise


if __name__ == "__main__":
    main()
