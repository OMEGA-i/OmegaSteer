"""MotionBricks adapter for grouped finite scalar quantization (8 x 32 channels)."""

import torch
from motionbricks.tokenizer.neural_modules.tokenizer import TokenizerAutoencoder
from torch import nn

from vector_quantize_pytorch import FSQ


class GroupedFSQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_norm = nn.LayerNorm(32, elementwise_affine=False)
        self.groups = nn.ModuleList(
            [nn.ModuleDict({"fsq": FSQ(levels=[10], dim=32)}) for _ in range(8)]
        )

    def encode(self, x):
        parts = x.float().transpose(1, 2).chunk(8, dim=-1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            normalized = [self.input_norm(v) for v in parts]
            projected = torch.cat(
                [q["fsq"].project_in(v) for q, v in zip(self.groups, normalized)], -1
            )
            mean = projected.mean(dim=(0, 1))
            std = (projected.var(dim=(0, 1), unbiased=False) + 1e-4).sqrt()
            self.distribution_loss = (mean.square() + (std - 1).square()).mean()
            outputs = [q["fsq"](v) for q, v in zip(self.groups, normalized)]
        z = torch.cat([v[0] for v in outputs], -1).transpose(1, 2)
        ids = torch.stack([v[1] for v in outputs], -1)
        return z, ids

    def forward(self, x):
        z, ids = self.encode(x)
        perplexities = []
        self.health = {}
        for h in range(8):
            counts = torch.bincount(ids[..., h].reshape(-1), minlength=10).float()
            p = counts / counts.sum()
            perplexity = torch.exp(-(p * p.clamp_min(1e-10).log()).sum())
            perplexities.append(perplexity)
            self.health[f"fsq_head_{h}_perplexity"] = perplexity
            self.health[f"fsq_head_{h}_levels_used"] = (counts > 0).float().sum()
        return z, z.new_zeros(()), torch.stack(perplexities).mean()

    def forward_into_idx(self, x, fetch_overall_indices=True):
        ids = self.encode(x)[1]
        return (
            (ids * (10 ** torch.arange(8, device=ids.device))).sum(-1)
            if fetch_overall_indices
            else ids
        )

    def dequantize(self, ids, use_overall_indices=True):
        if use_overall_indices:
            ids = (ids[..., None] // (10 ** torch.arange(8, device=ids.device))) % 10
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return torch.cat(
                [q["fsq"].indices_to_codes(ids[..., h].long()) for h, q in enumerate(self.groups)],
                -1,
            )


class FSQTokenizer(TokenizerAutoencoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.code_dim != 256 or self._num_heads != 8:
            raise ValueError("FSQ contract requires 256 latent channels and 8 groups")
        self.quantizer = GroupedFSQ()
        self.quant_strategy = "fsq"

    def get_codebook(self):
        device = next(self.parameters()).device
        ids = torch.arange(10, device=device)
        return torch.stack([q["fsq"].indices_to_codes(ids) for q in self.quantizer.groups])

    def encode_into_idx(self, x, fetch_overall_indices=True):
        # Frozen labels must use the same full precision as tokenizer training.
        with torch.autocast(device_type=x.device.type, enabled=False):
            features = self.extract_feature(
                x.float(), self.encoder_input_feature_mode
            ).permute(0, 2, 1)
            return self.quantizer.forward_into_idx(
                self.encoder(features), fetch_overall_indices
            )

    def forward_decoder(
        self,
        x,
        target_cond,
        has_target_cond=None,
        external_cond=None,
        use_overall_indices=True,
        token_mask=None,
    ):
        from motionbricks.helper.data_training_util import (
            convert_sparse_cond_to_dense_cond_if_needed,
        )

        z = (
            self.quantizer.dequantize(x, use_overall_indices)
            .permute(0, 2, 1)
            .contiguous()
        )
        if target_cond is not None:
            target_cond, has_target_cond = convert_sparse_cond_to_dense_cond_if_needed(
                target_cond, has_target_cond, x.shape[1] * (2**self._down_t)
            )
            target_cond = self.extract_feature(
                target_cond, self.decoder_target_cond_feature_mode
            )
        decoded = self.decoder(
            z, external_cond, target_cond, has_target_cond, token_mask=token_mask
        )
        return {"recon_state": decoded.permute(0, 2, 1)}
