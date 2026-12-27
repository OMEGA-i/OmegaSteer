"""Geometry-aware reconstruction for the FSQ tokenizer experiment."""

import torch
import torch.nn.functional as F
from motionbricks.tokenizer.models.motion_tokenizer import MotionTokenizerModel


class StableTokenizerModel(MotionTokenizerModel):
    def loss(self, batch, pose_net_output, root_net_output):
        losses = super().loss(batch, pose_net_output, root_net_output)
        losses.update(getattr(self.pose_net.quantizer, "health", {}))
        pred = pose_net_output["recon_state"]
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            actual = self.local_motion_rep.inverse(pred, is_normalized=True)[
                "posed_joints"
            ]
            target = self.local_motion_rep.inverse(
                batch["local_motions"].float(),
                is_normalized=True,
                joint_positions_from="ric_data",
            )["posed_joints"]
            actual = actual - actual[:, :, :1]
            target = target - target[:, :, :1]
            fk_loss = F.l1_loss(actual, target)
            rot = self.local_motion_rep.unnormalize(pred)[
                ..., self.local_motion_rep.indices["global_rot_data"]
            ].reshape(*pred.shape[:2], -1, 6)
            a, b = rot[..., :3], rot[..., 3:]
            manifold = (
                (a.norm(dim=-1) - 1).square()
                + (b.norm(dim=-1) - 1).square()
                + (a * b).sum(-1).square()
            ).mean()
            losses["fk_position_loss"] = fk_loss
            losses["rotation_manifold_loss"] = manifold
            losses["root_relative_mpjpe_m"] = (actual - target).norm(dim=-1).mean()
            distribution = self.pose_net.quantizer.distribution_loss
            losses["fsq_distribution_loss"] = distribution
            losses["loss"] = (
                losses["loss"] + fk_loss + 0.1 * manifold + 0.01 * distribution
            )
        return losses
