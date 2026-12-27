"""Train the official MotionBricks modules on prepared robot BONES features."""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .selection import sha256
from .source import UPSTREAM_COMMIT, activate


def build_model(
    upstream,
    stage,
    rep,
    steps,
    tokenizer=None,
    learning_rate=None,
    quantizer="fsq",
    preset="adapted",
    schedule_steps=None,
):
    if quantizer != "fsq":
        raise ValueError("Ω-Steer supports FSQ only")
    from hydra.utils import instantiate
    from omegaconf import OmegaConf, open_dict

    from .resume_schedule import install

    install()

    config = OmegaConf.load(
        upstream / "out" / f"motionbricks_{stage}" / "version_1/hparams.yaml"
    )
    with open_dict(config):
        if quantizer == "fsq":
            if stage != "root":
                config.model.pose_tokenizer_network._target_ = (
                    "omega_steer.fsq_adapter.FSQTokenizer"
                )
            if stage == "tokenizer":
                config.model._target_ = (
                    "omega_steer.fsq_training.StableTokenizerModel"
                )
            if preset != "official":
                config.model.optimizer._target_ = "torch.optim.AdamW"
                config.model.optimizer.lr = 1e-4
                config.model.optimizer.weight_decay = 1e-4
        if preset == "official":
            # Keep the full official curriculum on a proportionally shorter clock.
            horizon = schedule_steps or (
                steps if steps in (100000, 200000) else 2000001
            )
            if horizon not in (100000, 200000, 2000001):
                raise ValueError("Unsupported official schedule horizon")
            scale = horizon / int(config.trainer.max_steps)
            config.model.scheduler.num_warmup_steps = max(
                1, round(int(config.model.scheduler.num_warmup_steps) * scale)
            )
            config.model.args.keyframe_num_warmup_steps = max(
                1, round(int(config.model.args.keyframe_num_warmup_steps) * scale)
            )
        config.trainer.max_steps = steps
        config.id = "omega_steer"
        config.run_dir = "."
        config.out_dir = "."
        config.model.scheduler.num_training_steps = schedule_steps or steps
        # A short explicit run must not spend its whole budget in 10k warmup.
        if preset != "official":
            config.model.scheduler.num_warmup_steps = min(10000, max(1, steps // 20))
        if learning_rate is not None:
            config.model.optimizer.lr = learning_rate
            config.model.scheduler.final_lr = min(
                float(config.model.scheduler.final_lr), learning_rate / 10
            )
        if stage == "pose":
            if tokenizer is None or not Path(tokenizer).is_file():
                raise ValueError("Pose training requires a trained embodiment tokenizer")
            config.model.args.tokenizer_model_ckpt_path = str(Path(tokenizer).resolve())
    model_config = copy.deepcopy(config.model)
    pose = (
        None
        if stage == "root"
        else instantiate(
            model_config.pose_tokenizer_network, motion_rep=rep.dual_rep.local_motion_rep
        )
    )
    kwargs = {
        "pose_tokenizer_network": pose,
        "root_tokenizer_network": None,
        "motion_rep": rep,
        "optimizer": instantiate(model_config.optimizer),
        "scheduler": instantiate(model_config.scheduler),
    }
    if stage != "tokenizer":
        kwargs["backbone_network"] = instantiate(
            model_config.backbone_network, motion_rep=rep, _recursive_=False
        )
    model = instantiate(model_config, **kwargs, device="cpu", _recursive_=False)
    if stage == "pose":
        # Upstream sets an attribute named requires_grad_; explicitly freeze the
        # actual parameters and preserve deterministic FSQ labels.
        for parameter in model.pose_net.parameters():
            parameter.requires_grad_(False)
        model.pose_net.eval()
    return model, config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--embodiment", choices=("g1", "a3", "h2", "sih2300"), required=True)
    p.add_argument("--stage", choices=("tokenizer", "root", "pose"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--stop-at-step", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accumulate-grad-batches", type=int, default=1)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--quantizer", choices=("fsq",), default="fsq")
    p.add_argument("--preset", choices=("adapted", "official"), default="adapted")
    p.add_argument("--schedule-steps", type=int, choices=(100000, 200000, 2000001))
    p.add_argument("--window-batch-size", type=int)
    p.add_argument("--condition-warmup-steps", type=int)
    p.add_argument("--pose-activation-checkpoint", action="store_true")
    p.add_argument("--pose-checkpoint-layers", type=int)
    p.add_argument("--reconfigure-window-batch", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--diagnostic-max-window", action="store_true")
    p.add_argument("--diagnostic-validation", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--expand-to-full-data", action="store_true")
    p.add_argument("--extend-schedule", action="store_true")
    p.add_argument("--continue-from", type=Path)
    p.add_argument("--profile", action="store_true")
    p.add_argument(
        "--compute-reuse",
        "--diagnostic-compute-reuse",
        dest="diagnostic_compute_reuse",
        action="store_true",
    )
    p.add_argument(
        "--window-loading",
        "--diagnostic-window-loading",
        dest="diagnostic_window_loading",
        action="store_true",
    )
    p.add_argument("--feature-cache-size", type=int, default=128)
    p.add_argument("--batches-per-epoch", type=int, default=0)
    p.add_argument("--sampling", choices=("official", "gpu-native"), default="official")
    p.add_argument("--pretrained", type=Path)
    p.add_argument("--motion-selection", type=Path)
    p.add_argument("--validation-every", type=int, default=1000)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--root-unfreeze-step", type=int)
    p.add_argument("--full-training", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--validation-batches", type=int)
    p.add_argument("--precision", choices=("32-true", "bf16-mixed"), default="32-true")
    a = p.parse_args()
    if a.accumulate_grad_batches < 1:
        p.error("accumulate-grad-batches must be positive")
    if a.preset == "official":
        expected_batch = (
            2048
            if a.stage == "root" or (a.stage == "pose" and a.window_batch_size == 4096)
            else 4096
        )
        if a.learning_rate is not None or a.motion_selection or a.root_unfreeze_step:
            p.error("Official preset forbids LR/subset/adapter overrides")
        if not a.diagnostic and (
            a.steps != (a.schedule_steps or 2000001)
            or a.batch_size * a.accumulate_grad_batches != expected_batch
            or a.precision != "32-true"
        ):
            p.error(
                "Official preset requires its configured horizon, FP32 and official global batch"
            )
    if a.window_batch_size is not None:
        expected_windows = 8192 if a.stage == "tokenizer" else 4096
        if (
            (not a.diagnostic and a.window_batch_size != expected_windows)
            or a.window_batch_size < 2
            or a.accumulate_grad_batches != 1
            or a.batch_size * 2 != a.window_batch_size
            or a.sampling != "gpu-native"
        ):
            p.error(
                "Single-window preset requires official window count, half-sized source pool, no accumulation and GPU-native sampling"
            )
    if a.condition_warmup_steps is not None and a.condition_warmup_steps <= 0:
        p.error("Condition warmup must be positive")
    if a.reconfigure_window_batch and not a.resume:
        p.error("Explicit reconfiguration requires an in-place resume")
    restore_path = a.continue_from or a.resume
    if a.expand_to_full_data and (not a.resume or a.motion_selection):
        p.error("Full-data expansion requires in-place resume without selection")
    if a.continue_from and (a.resume or not a.full_training):
        p.error("Continuation requires full training and a separate new run")
    if a.full_training and a.root_unfreeze_step is not None:
        p.error("Full-training starts fresh optimizer state with no adapter-only phase")
    if a.workers < 0 or (a.max_seconds is not None and a.max_seconds <= 0):
        p.error("Invalid workers/time budget")
    torch.set_float32_matmul_precision("high")
    if not a.pretrained and not a.diagnostic:
        p.error(
            "Formal training requires --pretrained; random initialization is diagnostic only"
        )
    if (
        a.stage == "pose"
        and not a.motion_selection
        and not a.diagnostic
        and not a.full_training
    ):
        p.error("Formal pose fine-tuning requires a parkour/replay --motion-selection")
    if a.steps < 1 or a.batch_size < 1 or a.validation_every < 1:
        p.error("steps and batch size must be positive")
    if a.learning_rate is not None and a.learning_rate <= 0:
        p.error("learning rate must be positive")
    if a.root_unfreeze_step is not None and (
        a.stage != "root" or not a.pretrained or not 0 < a.root_unfreeze_step < a.steps
    ):
        p.error(
            "root unfreeze requires a pretrained root and a step strictly inside the budget"
        )
    if a.stop_at_step is not None and not 0 < a.stop_at_step <= a.steps:
        p.error("stop-at-step must be within the scheduler horizon")
    upstream = activate(a.upstream)
    if (a.diagnostic_compute_reuse or a.diagnostic_window_loading) and not (
        a.precision == "32-true"
        and a.stage == "tokenizer"
        and a.quantizer == "fsq"
        and a.sampling == "gpu-native"
        and a.window_batch_size
    ):
        p.error("Optimizations require an FP32 FSQ tokenizer with explicit windows")
    if a.quantizer == "fsq":
        from .stable_geometry import install

        install()
        torch.set_float32_matmul_precision("highest")
    import lightning.pytorch as pl
    from motionbricks.data.synthetic_dataset import (
        collate_batch,
    )  # padding only, no synthetic Dataset
    from omegaconf import OmegaConf
    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger, Logger
    from lightning.pytorch.profilers import SimpleProfiler
    from torch.utils.data import DataLoader, RandomSampler

    from .data import FeatureDataset

    train_dataset_type = FeatureDataset
    if a.diagnostic_window_loading:
        from .window_data import WindowFeatureDataset

        train_dataset_type = WindowFeatureDataset
    if a.embodiment in ("g1", "a3", "h2", "sih2300"):
        from omega_steer.representation import make_representation as robot_representation
        from functools import partial
        make_representation = partial(robot_representation, embodiment=a.embodiment)
    else:
        from .representation import make_representation

    manifest = json.loads((a.features / "manifest.json").read_text())
    if manifest.get("planner_fps") != 25 or manifest.get("embodiment") != a.embodiment:
        raise ValueError("Expected matching embodiment 25 FPS features")
    if manifest.get("diagnostic") and not a.diagnostic:
        raise ValueError("Diagnostic features cannot enter formal training")
    if manifest["contract"]["xml_sha256"] != sha256(a.xml):
        raise ValueError("Feature/XML mismatch")
    from .coordinates import validate_coordinates
    validate_coordinates(a.embodiment, manifest["contract"], sha256(a.xml))
    for name, digest in manifest["stats_sha256"].items():
        if sha256(a.features / "stats" / name) != digest:
            raise ValueError("Training normalization changed")
    if a.stage == "pose":
        if a.tokenizer is None:
            p.error("--tokenizer is required for pose training")
        parent_audit = json.loads((a.tokenizer.parent / "audit.json").read_text())
        if parent_audit["stage"] != "tokenizer" or parent_audit[
            "feature_manifest_sha256"
        ] != sha256(a.features / "manifest.json"):
            raise ValueError("Tokenizer uses different embodiment/data/statistics")
        if parent_audit["diagnostic"] and not a.diagnostic:
            raise ValueError(
                "Diagnostic tokenizer cannot initialize formal pose training"
            )
    pl.seed_everything(a.seed, workers=True)
    torch.set_num_threads(4)
    rep = make_representation(a.xml, a.features / "stats")
    # The pinned root config disables off-range sampling and uses <=16*4 frames.
    # Requiring 161 frames would exclude many short jumps from parkour SFT.
    minimum = 65
    dataset = train_dataset_type(
        a.features,
        rep,
        min_frames=minimum,
        selection=a.motion_selection,
        max_frames=900 if a.preset == "official" else 200,
    )
    validation = (
        None
        if a.diagnostic and not a.diagnostic_validation
        else FeatureDataset(
            a.features,
            rep,
            split="validation",
            min_frames=minimum,
            selection=a.motion_selection,
            max_frames=900 if a.preset == "official" else 200,
        )
    )
    dataset.cache_size = a.feature_cache_size
    if validation is not None:
        validation.cache_size = a.feature_cache_size
    model, config = build_model(
        upstream,
        a.stage,
        rep,
        a.steps,
        a.tokenizer,
        a.learning_rate,
        a.quantizer,
        a.preset,
        schedule_steps=a.schedule_steps,
    )
    if a.diagnostic_max_window:
        if not a.diagnostic:
            p.error("Maximum-window stress test requires --diagnostic")
        config.model.args.min_tokens = config.model.args.max_tokens
        model.args["min_tokens"] = model.args["max_tokens"]
    if a.diagnostic_compute_reuse:
        from .compute_reuse import install as install_compute_reuse

        install_compute_reuse(model)
    condition_parent = None
    if a.stage == "root":
        from .condition_schedule import root_condition_warmup

        if restore_path:
            condition_parent = torch.load(
                restore_path, map_location="cpu", weights_only=False, mmap=True
            )["joystick_audit"]
        warmup = (
            int(config.model.args.keyframe_num_warmup_steps)
            if a.preset == "official"
            else root_condition_warmup(
                a.steps,
                int(config.model.args.keyframe_num_warmup_steps),
                condition_parent,
            )
        )
        config.model.args.keyframe_num_warmup_steps = warmup
        model.args["keyframe_num_warmup_steps"] = warmup
    if a.condition_warmup_steps is not None:
        config.model.args.keyframe_num_warmup_steps = a.condition_warmup_steps
        model.args["keyframe_num_warmup_steps"] = a.condition_warmup_steps
        if a.stage == "root":
            warmup = a.condition_warmup_steps
    if a.window_batch_size is not None:
        config.model.args.batchsize_mul_factor = 1
        model.args["batchsize_mul_factor"] = 1
    if a.pose_checkpoint_layers is not None and not a.pose_activation_checkpoint:
        p.error("Layer count requires --pose-activation-checkpoint")
    if a.pose_activation_checkpoint:
        if a.stage != "pose":
            p.error("Activation recomputation is only supported for pose")
        from .activation_memory import install as install_activation_memory

        checkpoint_layers = install_activation_memory(model, a.pose_checkpoint_layers)
    if a.stage == "root" and config.model.args.prob_off_range_target_token != 0:
        raise ValueError(
            "Root minimum-length contract requires off-range sampling disabled"
        )
    migration = None
    if a.pretrained:
        from .pretrained import transfer

        migration = transfer(
            model, a.stage, a.pretrained, full_training=a.full_training
        )
    audit = {
        "stage": a.stage,
        "embodiment": a.embodiment,
        **(
            {
                "quantizer": "smt_fsq_8x10_256",
                "geometry": "norm_floor_1e-2",
                "optimizer": "AdamAtan2" if a.preset == "official" else "AdamW",
                "fsq_sources": {
                    name: sha256(Path(__file__).parent / name)
                    for name in (
                        "fsq_adapter.py",
                        "fsq_training.py",
                        "stable_geometry.py",
                        "vendor/protomotions_normalize.py",
                    )
                },
            }
            if a.quantizer == "fsq"
            else {}
        ),
        "full_training": a.full_training,
        "precision": a.precision,
        "accumulate_grad_batches": a.accumulate_grad_batches,
        "effective_batch_size": a.batch_size * a.accumulate_grad_batches,
        "schedule_steps": a.schedule_steps or a.steps,
        "lr_warmup_steps": int(config.model.scheduler.num_warmup_steps),
        "workers": a.workers,
        "max_seconds": a.max_seconds,
        "validation_batches": a.validation_batches,
        "diagnostic": a.diagnostic,
        "diagnostic_max_window": a.diagnostic_max_window,
        "upstream_commit": UPSTREAM_COMMIT,
        "planner_fps": 25,
        "tracker_policy_hz": 50,
        "feature_manifest_sha256": sha256(a.features / "manifest.json"),
        "tokenizer_sha256": sha256(a.tokenizer) if a.tokenizer else None,
        "steps": a.steps,
        "batch_size": a.batch_size,
        "seed": a.seed,
        "eligible_clips": len(dataset),
        "minimum_frames": minimum,
        "validation_clips": len(validation) if validation is not None else 0,
        "validation_every": a.validation_every,
        "test_used": False,
        "perceptive": False,
        "initialization": f"official_pretrained_{a.embodiment}_boundary_adaptation"
        if migration
        else f"fresh_{a.embodiment}_official_architecture",
        "migration": migration,
        "motion_selection_sha256": sha256(a.motion_selection)
        if a.motion_selection
        else None,
    }
    if a.preset == "official":
        audit["preset"] = "official"
        audit["max_crop_frames"] = 900
        audit["optimizer_target"] = str(config.model.optimizer._target_)
        audit["condition_warmup_steps"] = int(
            config.model.args.keyframe_num_warmup_steps
        )
        audit["preset_config_sha256"] = sha256(
            upstream / "out" / f"motionbricks_{a.stage}" / "version_1/hparams.yaml"
        )
    if a.stage == "root" and (
        condition_parent is None or "root_condition_warmup_steps" in condition_parent
    ):
        audit["root_condition_warmup_steps"] = warmup
    if a.window_batch_size is not None:
        audit["window_batch_size"] = a.window_batch_size
        audit["source_clip_pool"] = a.batch_size
        audit["batchsize_mul_factor"] = 1
    if a.pose_activation_checkpoint:
        audit["pose_activation_checkpoint"] = True
        audit["pose_checkpoint_layers"] = checkpoint_layers
    if a.condition_warmup_steps is not None:
        audit["condition_warmup_steps"] = a.condition_warmup_steps
    if a.batches_per_epoch:
        audit["batches_per_epoch"] = a.batches_per_epoch
    if a.sampling == "gpu-native":
        from . import sampling

        sampling.install(
            model, minimum, a.window_batch_size, a.diagnostic_window_loading
        )
        if a.diagnostic_compute_reuse or a.diagnostic_window_loading:
            audit["execution_optimizations"] = {
                "source_sha256": {
                    name: sha256(Path(__file__).with_name(name + ".py"))
                    for name in ("compute_reuse", "window_data", "sampling")
                },
                "compute_reuse": a.diagnostic_compute_reuse,
                "window_loading": a.diagnostic_window_loading,
                "sampling_rng": "cpu_worker" if a.diagnostic_window_loading else "cuda",
            }
        audit["sampling"] = {
            "implementation": "worker-short-windows"
            if a.diagnostic_window_loading
            else "gpu-native",
            "validation_implementation": "gpu-native",
            "source_sha256": sha256(Path(sampling.__file__)),
            "rng": "cpu_worker_same_distribution_new_stream"
            if a.diagnostic_window_loading
            else "torch_device_multinomial_and_randint",
            "distribution": "all_valid_clips_then_length_weighted_replacement",
        }
    if a.learning_rate is not None:
        audit["learning_rate"] = a.learning_rate
    if a.stage == "root":
        audit["root_unfreeze_step"] = a.root_unfreeze_step
        audit["root_training"] = (
            "full_from_step_zero"
            if a.full_training
            else ("adapter_then_full" if a.root_unfreeze_step else "adapter_only")
        )
    parent_audit = None
    if restore_path:
        # The checkpoint is authoritative, including after an interrupted resume
        # wrote an updated audit but had not yet saved its first new checkpoint.
        parent_audit = torch.load(
            restore_path, map_location="cpu", weights_only=False, mmap=True
        )["joystick_audit"]
        mutable = {
            "accumulate_grad_batches",
            "effective_batch_size",
            "steps",
            "batch_size",
            "workers",
            "max_seconds",
            "validation_every",
            "continuation",
            "batches_per_epoch",
            "sampling",
        }
        if a.diagnostic_compute_reuse or a.diagnostic_window_loading:
            # Explicit execution-only migration; all model/data/schedule checks remain.
            mutable.add("execution_optimizations")
        if a.reconfigure_window_batch:
            mutable.update(
                {
                    "window_batch_size",
                    "source_clip_pool",
                    "batchsize_mul_factor",
                    "pose_activation_checkpoint",
                    "condition_warmup_steps",
                    "root_condition_warmup_steps",
                }
            )
        if a.expand_to_full_data:
            mutable.update(
                {"motion_selection_sha256", "eligible_clips", "validation_clips"}
            )
        if {k: v for k, v in audit.items() if k not in mutable} != {
            k: v for k, v in parent_audit.items() if k not in mutable
        }:
            raise ValueError("Continuation changes data/model/initialization contract")
        audit["continuation"] = {
            "checkpoint": str(restore_path.resolve()),
            "sha256": sha256(restore_path),
            "reason": "Resume within original run"
            if a.resume
            else "Explicit run migration",
            "scheduler": "retain current step, LR and warmup; retarget remaining cosine horizon",
        }
    if a.resume:
        if a.resume.resolve().parent != a.output.resolve():
            raise ValueError("Resume checkpoint must belong to this run")
        with (a.output / "resume_history.jsonl").open("a") as history:
            history.write(
                json.dumps(
                    {
                        "time": time.time(),
                        "previous_audit": parent_audit,
                        "resumed_audit": audit,
                    }
                )
                + "\n"
            )
        (a.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    OmegaConf.save(config, a.output / "upstream_config.yaml")

    if validation is not None:
        upstream_type = type(model)

        class WithValidation(upstream_type):
            def log(self, name, value, *args, **kwargs):
                if getattr(self, "validating_planner", False):
                    name = name.replace("train_", "validation_")
                    kwargs.update(on_step=False, on_epoch=True)
                return super().log(name, value, *args, **kwargs)

            def validation_step(self, batch, batch_idx):
                self.validating_planner = True
                try:
                    if a.stage == "tokenizer":
                        loss = super().training_step(batch, batch_idx)
                    else:
                        info = {}
                        super().training_step(
                            batch, batch_idx, use_outside_training=True, meta_info=info
                        )
                        losses = info.get("losses", {})
                        loss = losses.get("loss")
                        for key, value in losses.items():
                            self.log(
                                f"loss/validation_{key}",
                                value,
                                on_step=False,
                                on_epoch=True,
                                batch_size=batch["batch_size"],
                            )
                    if loss is None or not torch.isfinite(loss).all():
                        raise FloatingPointError("Missing/nonfinite validation loss")
                    return loss
                finally:
                    self.validating_planner = False

        model.__class__ = WithValidation

    class FiniteTraining(pl.Callback):
        def on_fit_start(self, trainer, module):
            self.frozen_state = {
                name: value.detach().cpu().clone()
                for name, value in module.state_dict().items()
                if (a.stage == "pose" and name.startswith("pose_net."))
                or (
                    a.pretrained
                    and not a.full_training
                    and a.stage == "tokenizer"
                    and "quantizer" in name
                )
            }
            self.root_unfrozen = False
            self.root_frozen_state = {}
            if a.root_unfreeze_step is not None:
                from .pretrained import BOUNDARIES

                self.root_unfrozen = trainer.global_step >= a.root_unfreeze_step
                for name, parameter in module.named_parameters():
                    parameter.requires_grad_(
                        self.root_unfrozen or name.startswith(BOUNDARIES["root"])
                    )
                if not self.root_unfrozen:
                    self.root_frozen_state = {
                        name: value.detach().cpu().clone()
                        for name, value in module.state_dict().items()
                        if not name.startswith(BOUNDARIES["root"])
                    }

        def on_train_start(self, trainer, module):
            if restore_path:
                original = torch.load(
                    restore_path, map_location="cpu", weights_only=False, mmap=True
                )
                if trainer.global_step != original["global_step"]:
                    raise ValueError("Continuation lost global training step")
                for name, value in module.state_dict().items():
                    if not torch.equal(
                        value.detach().cpu(), original["state_dict"][name]
                    ):
                        raise ValueError(
                            f"Continuation changed model state before training: {name}"
                        )
                restored = trainer.optimizers[0].state_dict()
                for parameter, values in original["optimizer_states"][0][
                    "state"
                ].items():
                    for name, value in values.items():
                        actual = restored["state"][parameter][name]
                        if isinstance(value, torch.Tensor):
                            if not torch.equal(actual.cpu(), value):
                                raise ValueError(
                                    "Continuation changed optimizer tensor"
                                )
                        elif actual != value:
                            raise ValueError("Continuation changed optimizer counter")
                scheduler = trainer.lr_scheduler_configs[0].scheduler
                # The current run is still in linear warmup: preserve its exact
                # step, optimizer LR, warmup and moments, update only the horizon.
                if (
                    scheduler.num_training_steps != a.steps
                    and scheduler.last_epoch >= scheduler.num_warmup_steps
                ):
                    if not a.extend_schedule:
                        raise ValueError(
                            "Cosine-phase continuation needs --extend-schedule"
                        )
                    scheduler.joystick_anchor_step = scheduler.last_epoch
                    scheduler.joystick_anchor_lrs = [
                        g["lr"] for g in trainer.optimizers[0].param_groups
                    ]
                scheduler.num_training_steps = a.steps
                (a.output / "resume_verified.json").write_text(
                    json.dumps(
                        {
                            "global_step": trainer.global_step,
                            "scheduler_step": scheduler.last_epoch,
                            "warmup_steps": scheduler.num_warmup_steps,
                            "optimizer_lr": trainer.optimizers[0].param_groups[0]["lr"],
                            "optimizer_state_entries": len(trainer.optimizers[0].state),
                            "model_and_optimizer_exact_match": True,
                            "checkpoint_sha256": audit["continuation"]["sha256"],
                        },
                        indent=2,
                    )
                    + "\n"
                )
            self.phase_samples = []
            self.phase_events = {}
            self.initial_step = trainer.global_step
            self.started = time.monotonic()
            self.timing_started = None

        def on_validation_epoch_start(self, trainer, module):
            self.validation_rng = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            )
            random.seed(a.seed)
            np.random.seed(a.seed)
            torch.manual_seed(a.seed)

        def on_validation_epoch_end(self, trainer, module):
            python, numpy, cpu, cuda = self.validation_rng
            random.setstate(python)
            np.random.set_state(numpy)
            torch.set_rng_state(cpu)
            if cuda:
                torch.cuda.set_rng_state_all(cuda)

        def on_save_checkpoint(self, trainer, module, checkpoint):
            for name, expected in self.frozen_state.items():
                if not torch.equal(module.state_dict()[name].cpu(), expected):
                    raise ValueError(f"Frozen tokenizer state changed: {name}")
            checkpoint["joystick_audit"] = audit

        def on_load_checkpoint(self, trainer, module, checkpoint):
            expected = parent_audit if restore_path else audit
            if checkpoint.get("joystick_audit") != expected:
                raise ValueError("Checkpoint provenance mismatch")
            if restore_path:
                # The launcher already deducted elapsed wall time. Do not count
                # the old Timer twice; restart sampling for the changed batch.
                for key in list(checkpoint.get("callbacks", {})):
                    if key.startswith(("Timer", "ModelCheckpoint")):
                        del checkpoint["callbacks"][key]
                progress = checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]
                progress["current"] = {key: 0 for key in progress["current"]}
                progress["is_last_batch"] = False

        def phase_event(self, name):
            if a.profile and a.device == "gpu":
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                self.phase_events[name] = event

        def on_before_backward(self, trainer, module, loss):
            self.phase_event("forward")

        def on_after_backward(self, trainer, module):
            self.phase_event("backward")

        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            self.phase_event("start")
            if (
                a.root_unfreeze_step is not None
                and not self.root_unfrozen
                and trainer.global_step >= a.root_unfreeze_step
            ):
                for name, expected in self.root_frozen_state.items():
                    if not torch.equal(module.state_dict()[name].cpu(), expected):
                        raise ValueError(
                            f"Root body changed during adapter warmup: {name}"
                        )
                baseline = a.output / "adapter_baseline.ckpt"
                if not baseline.exists():
                    trainer.save_checkpoint(baseline)
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
                self.root_unfrozen = True
                self.root_frozen_state.clear()
                print(
                    f"Root body unfrozen at step {trainer.global_step}; adapter baseline retained",
                    flush=True,
                )
            if a.stage == "pose":
                module.pose_net.eval()
            if a.stage == "tokenizer" and a.pretrained and not a.full_training:
                module.pose_net.quantizer.eval()

        def on_before_optimizer_step(self, trainer, module, optimizer):
            self.phase_event("check_start")
            from .gradient_health import check_gradient_health

            if a.diagnostic_compute_reuse:
                from .compute_reuse import check_gradient_health

            norm = check_gradient_health(module.parameters())
            module.log("health/gradient_norm", norm, on_step=True, on_epoch=False)
            self.phase_event("check_end")

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.phase_event("end")
            if self.phase_events:
                self.phase_events["end"].synchronize()
                names = (
                    "start",
                    "forward",
                    "backward",
                    "check_start",
                    "check_end",
                    "end",
                )
                self.phase_samples.append(
                    {
                        f"{left}_to_{right}_ms": self.phase_events[left].elapsed_time(
                            self.phase_events[right]
                        )
                        for left, right in zip(names, names[1:])
                    }
                )
                (a.output / "cuda_phases.json").write_text(
                    json.dumps(
                        {
                            "steps": len(self.phase_samples),
                            "mean_ms": {
                                key: sum(row[key] for row in self.phase_samples)
                                / len(self.phase_samples)
                                for key in self.phase_samples[0]
                            },
                            "note": "CUDA stream elapsed latency includes CPU enqueue gaps; not kernel-only utilization",
                        },
                        indent=2,
                    )
                    + "\n"
                )
            if (
                self.timing_started is None
                and trainer.global_step == self.initial_step + 20
            ):
                # With accumulation, several batch-end callbacks share a step.
                # Start once at the optimizer boundary, not at the last microbatch.
                self.timing_started = time.monotonic()
            if (
                self.timing_started is not None
                and trainer.global_step > self.initial_step + 20
            ):
                timing = {
                    "step": trainer.global_step,
                    "seconds_per_step": (time.monotonic() - self.timing_started)
                    / (trainer.global_step - self.initial_step - 20),
                    "elapsed_seconds": time.monotonic() - self.started,
                    "batch_size": a.batch_size,
                    "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
                    if a.device == "gpu"
                    else 0,
                    "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20
                    if a.device == "gpu"
                    else 0,
                }
                if trainer.global_step % 100 == 0 or trainer.global_step == a.steps:
                    (a.output / "throughput.json").write_text(
                        json.dumps(timing, indent=2) + "\n"
                    )
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if loss is None or not torch.isfinite(loss).all():
                raise FloatingPointError("Missing/nonfinite training loss")

    sampler = (
        RandomSampler(
            dataset, replacement=False, num_samples=a.batch_size * a.batches_per_epoch
        )
        if a.batches_per_epoch
        else None
    )
    train_collate = val_collate = collate_batch
    if a.diagnostic_window_loading:
        from .window_data import WindowCollator

        def make_collate(ds):
            return WindowCollator(
                ds,
                model.args["min_tokens"],
                model.args["max_tokens"],
                model.get_num_frames_per_code(),
                a.window_batch_size,
            )

        train_collate = make_collate(dataset)
        # Validation keeps main-process seeded sampling and the original loader.
    loader = DataLoader(
        dataset,
        batch_size=a.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=a.workers,
        pin_memory=a.device == "gpu",
        persistent_workers=a.workers > 0,
        collate_fn=train_collate,
    )
    val_loader = (
        None
        if validation is None
        else DataLoader(
            validation,
            batch_size=a.batch_size,
            num_workers=a.workers,
            pin_memory=a.device == "gpu",
            persistent_workers=a.workers > 0,
            collate_fn=val_collate,
        )
    )

    class DurableScalars(Logger):
        @property
        def name(self):
            return "omega_steer_scalars"

        @property
        def version(self):
            return 0

        def log_hyperparams(self, params):
            pass  # The audited configuration is recorded separately.

        def log_metrics(self, metrics, step):
            values = {key: float(value) for key, value in metrics.items()}
            values["optimizer/global_step"] = int(step)
            with (a.output / "scalars.jsonl").open("a") as stream:
                stream.write(
                    json.dumps({"step": int(step), "metrics": values}, allow_nan=False)
                    + "\n"
                )

    trainer = pl.Trainer(
        profiler=SimpleProfiler(dirpath=a.output, filename="profile")
        if a.profile
        else None,
        max_steps=a.stop_at_step or a.steps,
        accelerator=a.device,
        devices=1,
        precision=a.precision,
        accumulate_grad_batches=a.accumulate_grad_batches,
        max_time={"seconds": int(a.max_seconds)} if a.max_seconds else None,
        limit_val_batches=a.validation_batches if a.validation_batches else 1.0,
        gradient_clip_val=config.trainer.gradient_clip_val,
        enable_progress_bar=False,
        logger=[CSVLogger(str(a.output), name="metrics"), DurableScalars()],
        log_every_n_steps=50,
        callbacks=[
            FiniteTraining(),
            LearningRateMonitor(logging_interval="step"),
            ModelCheckpoint(
                dirpath=a.output,
                enable_version_counter=False,
                save_last=True,
                every_n_train_steps=min(1000, a.steps),
                save_top_k=0,
            ),
        ],
        num_sanity_val_steps=0,
        check_val_every_n_epoch=None,
        val_check_interval=a.validation_every
        * (a.accumulate_grad_batches if a.preset == "official" else 1),
    )
    if val_loader is not None:
        trainer.callbacks.append(
            ModelCheckpoint(
                dirpath=a.output,
                enable_version_counter=False,
                filename="best",
                monitor="loss/validation_loss",
                mode="min",
                save_top_k=1,
                save_on_train_epoch_end=False,
            )
        )
    trainer.fit(
        model,
        train_dataloaders=loader,
        val_dataloaders=val_loader,
        ckpt_path=a.continue_from or a.resume,
    )
    if val_loader is not None:
        final_metrics = trainer.validate(model, dataloaders=val_loader)
        (a.output / "evaluation.json").write_text(json.dumps({
            "stage": a.stage, "global_step": trainer.global_step,
            "split": "validation", "seed": a.seed, "metrics": final_metrics,
            "physical_quality_verified": False,
        }, indent=2, allow_nan=False) + "\n")
    trainer.save_checkpoint(a.output / "last.ckpt")
    (a.output / "completed.json").write_text(
        json.dumps(
            {
                "global_step": trainer.global_step,
                "checkpoint_sha256": sha256(a.output / "last.ckpt"),
                "quality_passed": False,
                "scheduler_horizon": a.steps,
                "requested_stop_step": a.stop_at_step,
                "stop_reason": "user_step_limit"
                if a.stop_at_step and trainer.global_step >= a.stop_at_step
                else "step_budget"
                if trainer.global_step >= a.steps
                else "time_budget",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
