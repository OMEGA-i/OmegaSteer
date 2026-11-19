"""GPU-native segment sampling for the pinned SOMA MotionBricks contract."""

import ast
import importlib
import inspect
import textwrap
from functools import partial

import torch


def gather_segments(motions, chosen_ids, starts, num_frames):
    """Read only final segments, without full-clip copies or feature-tiled indices."""
    frames = starts[:, None] + torch.arange(num_frames + 1, device=motions.device)
    return motions[chosen_ids[:, None], frames]


def sample_segments(
    motions,
    motion_lengths,
    num_desired_frames,
    batchsize_mul_factor_for_segments,
    info=None,
    motion_rep=None,
    target_batch_size=None,
):
    """Preserve upstream sampling probabilities under the >=65-frame contract.

    Every input contributes one segment, then extra clips are drawn with
    replacement proportional to length minus desired frames. Start positions
    retain upstream's random-integer/modulo rule. CUDA RNG replaces NumPy/CPU
    RNG intentionally; the distribution, not the random sequence, is preserved.
    The caller verifies all clips have >=65 frames and requests <=64 frames.
    """
    if not 0 < num_desired_frames <= 64:
        raise ValueError("Native sampler requires 1..64 requested frames")
    if (
        batchsize_mul_factor_for_segments < 1
        or int(batchsize_mul_factor_for_segments) != batchsize_mul_factor_for_segments
    ):
        raise ValueError("Native sampler requires an integer batch multiplier >=1")
    batch_size = motions.shape[0]
    device = motions.device
    lengths = motion_lengths.to(device=device, non_blocking=True)
    chosen_ids = torch.arange(batch_size, device=device)
    desired = target_batch_size or batch_size * int(batchsize_mul_factor_for_segments)
    if desired < batch_size:
        raise ValueError("Window batch cannot be smaller than its source clip pool")
    extra = desired - batch_size
    if extra:
        # Upstream casts integer-valued float32 weights to float64 before drawing.
        weights = (lengths - num_desired_frames).to(torch.float64)
        additional = torch.multinomial(weights, extra, replacement=True)
        chosen_ids = torch.cat((chosen_ids, additional))
    starts = torch.randint(0, 31415926, (chosen_ids.shape[0],), device=device)
    starts = starts % (lengths[chosen_ids] - num_desired_frames)
    if info is not None:
        info["chosen_ids"] = chosen_ids
    return gather_segments(motions, chosen_ids, starts, num_desired_frames)


def install(model, minimum_frames, window_batch_size=None, prepared_windows=False):
    """Patch imported function bindings, leaving pinned upstream files untouched."""
    args = model.args
    frames_per_token = (
        model.get_num_frames_per_code()
        if hasattr(model, "get_num_frames_per_code")
        else model.backbone_net.get_num_frames_per_token()
    )
    if minimum_frames < 65 or args["max_tokens"] * frames_per_token > 64:
        raise ValueError("Native sampler requires all clips valid for every window")
    if args.get("prob_off_range_target_token", 0) != 0:
        raise ValueError("Native sampler does not support off-range windows")
    for cls in type(model).__mro__:
        module = importlib.import_module(cls.__module__)
        if hasattr(module, "sample_motion_segments_from_motion_clips"):
            module.sample_motion_segments_from_motion_clips = partial(
                sample_segments, target_batch_size=window_batch_size
            )

    if window_batch_size is not None:
        # Pinned upstream also uses its old multiplier to size heading/condition
        # tensors. Adapt those size expressions, preserving source validity checks.
        original = type(model).training_step
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
        replaced = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name)
                and target.id in {"actual_batch_size", "augmented_batch_size"}
                for target in node.targets
            ):
                node.value = ast.Constant(window_batch_size)
                replaced += 1
        expected = 1 if hasattr(model, "get_num_frames_per_code") else 2
        if replaced != expected:
            raise RuntimeError("Pinned upstream batch-size contract changed")
        if prepared_windows:
            if not hasattr(model, "get_num_frames_per_code"):
                raise ValueError(
                    "Prepared windows currently validated for tokenizer only"
                )
            changed = 0
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if names == ["num_codes"]:
                    node.value = ast.IfExp(
                        test=ast.parse(
                            '"sampled_num_codes" in batch', mode="eval"
                        ).body,
                        body=ast.parse('batch["sampled_num_codes"]', mode="eval").body,
                        orelse=node.value,
                    )
                    changed += 1
                elif (
                    names == ["motions"]
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "sample_motion_segments_from_motion_clips"
                ):
                    node.value = ast.IfExp(
                        test=ast.parse(
                            'batch.pop("sampled_num_codes", None) is not None',
                            mode="eval",
                        ).body,
                        body=ast.Name(id="motions", ctx=ast.Load()),
                        orelse=node.value,
                    )
                    changed += 1
            if changed != 2:
                raise RuntimeError("Pinned tokenizer sampling contract changed")
        namespace = dict(original.__globals__)
        exec(  # noqa: S102 -- compile only the pinned, locally imported method above
            compile(ast.fix_missing_locations(tree), inspect.getfile(original), "exec"),
            namespace,
        )
        adapted_step = namespace[original.__name__]
    else:
        adapted_step = None

    original_type = type(model)

    class NativeSampling(original_type):
        def transfer_batch_to_device(self, batch, device, dataloader_idx):
            # Upstream's pre-sampling validity branch needs only CPU metadata.
            # Keep it on CPU so that branch never synchronizes CUDA; the sampler
            # uploads the small lengths tensor once and draws everything on GPU.
            lengths = batch.pop("motion_len")
            result = super().transfer_batch_to_device(batch, device, dataloader_idx)
            result["motion_len"] = lengths
            return result

    if adapted_step is not None:
        NativeSampling.training_step = adapted_step
    model.__class__ = NativeSampling
