"""Held-out, unprompted FSQ reconstruction gate; never starts training itself."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from .source import activate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--embodiment", choices=("g1", "a3", "h2", "sih2300"), required=True)
    p.add_argument("--upstream", type=Path, default=Path(".cache/references/GR00T-WholeBodyControl"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--features", type=Path)
    a = p.parse_args()
    upstream = activate(a.upstream)
    from .stable_geometry import install

    install()
    from motionbricks.helper.data_training_util import extract_feature_from_motion_rep

    from .data import FeatureDataset
    from .pretrained import transfer
    if a.embodiment in ("g1", "a3", "h2", "sih2300"):
        from omega_steer.representation import make_representation as robot_representation
        from functools import partial
        make_representation = partial(robot_representation, embodiment=a.embodiment)
    else:
        from .representation import make_representation
    from .train import build_model

    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    torch.manual_seed(123)
    base = a.base
    rep = make_representation(
        a.xml, (a.features or base / "full_features") / "stats"
    )
    model, _ = build_model(upstream, "tokenizer", rep, 1000, quantizer="fsq")
    transfer(model, "tokenizer", base / "pretrained/tokenizer.ckpt", full_training=True)
    ds = FeatureDataset(a.features or base / "full_features", rep, split="validation", max_frames=65)
    chosen = np.linspace(0, len(ds) - 1, 64, dtype=int).tolist()
    raw = torch.stack([ds[i]["motion"][:65] for i in chosen]).cuda()
    model.cuda().eval()
    with torch.no_grad():
        raw = model.global_motion_rep.change_first_heading(
            raw, 0.0, is_normalized=True, to_normalize=True
        )
        local = model.motion_rep.dual_rep.global_to_local(
            raw,
            is_normalized=True,
            to_normalize=True,
            lengths=torch.full((64,), 65, device="cuda"),
        )[:, :64]
    a.output.mkdir(parents=True, exist_ok=True)
    report = {
        "implementation_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "validation_ids": [ds.rows[i]["motion_id"] for i in chosen],
        "conditions": "GT local root only; no pose prompt",
        "thresholds": {
            "mpjpe_mean_m": 0.12,
            "mpjpe_clip_p95_m": 0.25,
            "min_levels_used_per_head": 3,
            "min_perplexity_per_head": 1.5,
            "rotation_norm_valid_fraction": 0.95,
        },
        "results": {},
    }
    arrays = {}
    for name in ["initial", "trained"]:
        if name == "trained":
            ck = torch.load(
                a.checkpoint, map_location="cpu", weights_only=False, mmap=True
            )
            model.load_state_dict(ck["state_dict"])
            report["step"] = ck["global_step"]
        with torch.no_grad():
            external = extract_feature_from_motion_rep(
                local,
                model.local_motion_rep,
                model.pose_net.decoder_external_cond_feature_mode,
            )
            zeros = torch.zeros_like(local)
            mask = torch.zeros(local.shape[:2], dtype=torch.bool, device="cuda")
            result = model.pose_net(local, zeros, mask, external)
            recon = result["recon_state"]
            ids = model.pose_net.encode_into_idx(local, False)
            roundtrip = model.pose_net.forward_decoder(
                ids, zeros, mask, external, use_overall_indices=False
            )["recon_state"]
            shuffled = model.pose_net.forward_decoder(
                ids.flip(0), zeros, mask, external, use_overall_indices=False
            )["recon_state"]
            pred_shuffled = model.local_motion_rep.inverse(
                shuffled, is_normalized=True
            )["posed_joints"]
            pred = model.local_motion_rep.inverse(recon, is_normalized=True)[
                "posed_joints"
            ]
            gt = model.local_motion_rep.inverse(
                local, is_normalized=True, joint_positions_from="ric_data"
            )["posed_joints"]
            err = (
                ((pred - pred[:, :, :1]) - (gt - gt[:, :, :1]))
                .norm(dim=-1)
                .mean((1, 2))
            )
            hist = torch.stack(
                [torch.bincount(ids[..., h].flatten(), minlength=10) for h in range(8)]
            ).float()
            prob = hist / hist.sum(-1, keepdim=True)
            rot = model.local_motion_rep.unnormalize(recon)[
                ..., model.local_motion_rep.indices["global_rot_data"]
            ].reshape(*recon.shape[:2], -1, 6)
            norms = rot.reshape(64, 64, -1, 2, 3).norm(dim=-1)
            valid = ((norms > 0.7) & (norms < 1.3)).float().mean()
            report["results"][name] = {
                "token_decode_max_abs_difference": float(
                    (roundtrip - recon).abs().max()
                ),
                "shuffled_token_mpjpe_m": float(
                    ((pred_shuffled - pred_shuffled[:, :, :1]) - (gt - gt[:, :, :1]))
                    .norm(dim=-1)
                    .mean()
                ),
                "mpjpe_mean_m": float(err.mean()),
                "mpjpe_clip_p95_m": float(torch.quantile(err, 0.95)),
                "levels_used_per_head": (hist > 0).sum(-1).tolist(),
                "perplexity_per_head": torch.exp(
                    -(prob * prob.clamp_min(1e-10).log()).sum(-1)
                ).tolist(),
                "rotation_norm_valid_fraction": float(valid),
                "finite": bool(torch.isfinite(recon).all()),
                "smooth_l1": float(torch.nn.functional.smooth_l1_loss(recon, local)),
            }
            arrays[name + "_joints"] = pred.cpu().numpy()
            arrays["target_joints"] = gt.cpu().numpy()
    m = report["results"]["trained"]
    report["passed"] = (
        m["finite"]
        and m["token_decode_max_abs_difference"] < 1e-5
        and m["mpjpe_mean_m"] < 0.12
        and m["mpjpe_clip_p95_m"] < 0.25
        and min(m["levels_used_per_head"]) >= 3
        and min(m["perplexity_per_head"]) >= 1.5
        and m["rotation_norm_valid_fraction"] >= 0.95
    )
    np.savez_compressed(a.output / "reconstruction.npz", **arrays)
    (a.output / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["results"], indent=2))
    print("PASSED", report["passed"])


if __name__ == "__main__":
    main()
