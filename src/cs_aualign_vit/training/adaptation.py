"""End-to-end orchestration for POST adaptation."""

import logging
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset

from cs_aualign_vit.data.au_guidance import (
    compute_guidance,
    shuffle_valid_au,
    spatial_cache_identity,
)
from cs_aualign_vit.data.manifests import CLASSES, sha256
from cs_aualign_vit.training.au_alignment import compute_au_alignment
from cs_aualign_vit.training.au_class_prototypes import compute_class_au_loss, refresh_source_au_prototypes
from cs_aualign_vit.training.prototype_learning import compute_prototype_losses
from cs_aualign_vit.training.target_supervision import (
    TargetSupervision,
    refresh_target_supervision,
)

ADAPTATION_CHECKPOINT_VERSION = 4
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdaptationConfig:
    seed: int = 42
    max_epochs: int = 256
    kmeans_interval: int = 10
    fresh_pseudo_label_weight: float = 1.0
    str_epochs: tuple[int, ...] = tuple(range(25, 251, 25))
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.1
    amp: bool = False
    num_classes: int = 7
    au_mode: str = "off"
    au_g_scale: float = 1.0
    au_lambda_learning_rate: float = 0.01
    au_alignment_enabled: bool = False
    au_alignment_mode: str = "normal"
    au_alignment_objective: str = "batch_centroid"
    au_alignment_prototype_n_eff_min: float | None = None
    au_alignment_eta_class: float | None = None
    au_alignment_tau_mask: float | None = None
    au_alignment_n_eff_min: float | None = None
    au_alignment_q_c: tuple[float, ...] | None = None
    au_alignment_epsilon: float = 1.0e-8
    au_alignment_epsilon_weight: float = 1.0e-8
    au_alignment_r_target: float = 0.1
    au_alignment_eta: float | None = None
    au_spatial_mode: str = "landmark"
    au_spatial_peak_threshold: float = 0.8
    source_sampling_mode: str = "random"
    source_sampling_replacement: bool = True

    def __post_init__(self):
        if self.max_epochs < 1 or self.kmeans_interval < 1 or self.num_classes < 1:
            raise ValueError("Epoch counts, kmeans_interval and num_classes must be positive")
        if (
            type(self.fresh_pseudo_label_weight) not in (int, float)
            or not math.isfinite(self.fresh_pseudo_label_weight)
            or not 0 < self.fresh_pseudo_label_weight <= 1
        ):
            raise ValueError("fresh_pseudo_label_weight must be in (0, 1]")
        if any(epoch < 1 or epoch > self.max_epochs for epoch in self.str_epochs):
            raise ValueError("STR epochs must be inside the adaptation horizon")
        if tuple(sorted(set(self.str_epochs))) != self.str_epochs:
            raise ValueError("STR epochs must be unique and sorted")
        if self.au_mode not in {"off", "dynamic", "dynamic_shuffled"}:
            raise ValueError("au_mode must be off, dynamic, or dynamic_shuffled")
        if self.au_g_scale <= 0 or self.au_lambda_learning_rate <= 0:
            raise ValueError("AU scale and lambda learning rate must be positive")
        if type(self.au_alignment_enabled) is not bool:
            raise ValueError("au_alignment_enabled must be boolean")
        if self.au_alignment_mode not in {"normal", "shuffled"}:
            raise ValueError("au_alignment_mode must be normal or shuffled")
        if self.au_alignment_objective not in {"batch_centroid", "source_class_prototype"}:
            raise ValueError("Invalid au_alignment_objective")
        if self.au_spatial_mode not in {"landmark", "heatmap"}:
            raise ValueError("au_spatial_mode must be landmark or heatmap")
        if self.au_spatial_peak_threshold < 0:
            raise ValueError("au_spatial_peak_threshold must be non-negative")
        if self.source_sampling_mode not in {"random", "sqrt_balanced"}:
            raise ValueError("source_sampling_mode must be random or sqrt_balanced")
        if type(self.source_sampling_replacement) is not bool:
            raise ValueError("source_sampling_replacement must be boolean")
        if self.au_alignment_epsilon <= 0 or self.au_alignment_epsilon_weight < 0:
            raise ValueError("AU alignment epsilons are invalid")
        if self.au_alignment_r_target <= 0:
            raise ValueError("AU alignment r_target must be positive")
        if self.au_alignment_enabled:
            class_objective = self.au_alignment_objective == "source_class_prototype"
            if class_objective and self.au_alignment_mode != "normal":
                raise ValueError("Class AU alignment requires normal mode")
            values = (
                self.au_alignment_tau_mask,
                self.au_alignment_prototype_n_eff_min if class_objective else self.au_alignment_n_eff_min,
                self.au_alignment_eta_class if class_objective else self.au_alignment_eta,
            )
            if any(value is None or not math.isfinite(value) or value < 0 for value in values):
                raise ValueError("Enabled AU alignment requires non-negative calibrated values")
            if class_objective and self.au_alignment_prototype_n_eff_min <= 0:
                raise ValueError("prototype_n_eff_min must be positive")
            if (
                self.au_alignment_q_c is None
                or len(self.au_alignment_q_c) != 12
                or any(not math.isfinite(value) or value < 0 for value in self.au_alignment_q_c)
            ):
                raise ValueError("Enabled AU alignment requires 12 finite non-negative q_c values")


class AdaptationTrainer:
    """Own the POST update loop while delegating module internals to Tasks 1-5."""

    def __init__(
        self,
        *,
        model,
        prototype_banks,
        adversarial_module,
        optimizer,
        scheduler,
        source_loader,
        source_prototype_loader=None,
        source_prototype_manifest=None,
        target_loader,
        target_feature_loader,
        target_sample_ids,
        device,
        checkpoint_path,
        config=None,
        scaler=None,
        str_service=None,
        refresh_fn=refresh_target_supervision,
        source_checkpoint=None,
        source_au_cache=None,
        target_au_cache=None,
        source_spatial_cache=None,
        target_spatial_cache=None,
    ):
        self.model = model
        self.prototype_banks = prototype_banks
        self.adversarial_module = adversarial_module
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.source_loader = source_loader
        self.source_prototype_loader = source_prototype_loader
        self.source_prototype_manifest = Path(source_prototype_manifest).resolve() if source_prototype_manifest else None
        self.source_au_bank = None
        source_dataset = source_loader.dataset
        if isinstance(source_dataset, ConcatDataset):
            source_dataset = source_dataset.datasets[0]
        self.source_transform = getattr(source_dataset, "transform", None)
        self.target_loader = target_loader
        self.target_feature_loader = target_feature_loader
        self.target_sample_ids = list(target_sample_ids)
        self.device = torch.device(device)
        self.checkpoint_path = Path(checkpoint_path)
        self.config = config or AdaptationConfig()
        self.scaler = scaler
        self.str_service = str_service
        self.refresh_fn = refresh_fn
        self.source_checkpoint = str(source_checkpoint) if source_checkpoint is not None else None
        self.source_au_cache = Path(source_au_cache).resolve() if source_au_cache else None
        self.target_au_cache = Path(target_au_cache).resolve() if target_au_cache else None
        self.source_spatial_cache = (
            Path(source_spatial_cache).resolve() if source_spatial_cache else None
        )
        self.target_spatial_cache = (
            Path(target_spatial_cache).resolve() if target_spatial_cache else None
        )
        self.supervision = None
        self.completed_epoch = 0
        self.global_step = 0
        self.boundary_completed = True
        self._source_restored = False
        self._source_generator_state = None
        self._alignment_shuffle_generator = torch.Generator().manual_seed(
            self.config.seed + 2
        )

        config = self.config
        if config.amp and (self.device.type != "cuda" or scaler is None):
            raise ValueError("AMP requires a CUDA device and GradScaler")
        self._validate_loader(source_loader, "source")
        self._validate_loader(target_loader, "target")
        if self.config.au_alignment_enabled and self.config.au_alignment_objective == "source_class_prototype":
            if source_prototype_loader is None or self.source_prototype_manifest is None:
                raise ValueError("Class AU alignment requires a source prototype loader and manifest")
        self._validate_optimizer()
        if not self.target_sample_ids or len(set(self.target_sample_ids)) != len(
            self.target_sample_ids
        ):
            raise ValueError("target_sample_ids must be a non-empty unique sequence")
        if config.str_epochs and str_service is None:
            raise ValueError("Scheduled STR epochs require a str_service")
        if (config.au_mode != "off" or config.au_alignment_enabled) and (
            self.source_au_cache is None or self.target_au_cache is None
        ):
            raise ValueError("AU cache paths are required when AU features are enabled")
        if config.au_spatial_mode == "heatmap" and (
            config.au_mode == "off" and not config.au_alignment_enabled
        ):
            raise ValueError("Heatmap spatial guidance requires an enabled AU feature")
        if config.au_spatial_mode == "heatmap" and (
            self.source_spatial_cache is None or self.target_spatial_cache is None
        ):
            raise ValueError("Spatial cache paths are required for heatmap guidance")

        self.model.to(self.device)
        self.prototype_banks.to(self.device)
        self.adversarial_module.to(self.device)

    @staticmethod
    def _validate_loader(loader, domain):
        if not len(loader):
            dataset_size = len(loader.dataset) if hasattr(loader, "dataset") else "unknown"
            batch_size = getattr(loader, "batch_size", "unknown")
            drop_last = getattr(loader, "drop_last", "unknown")
            raise ValueError(
                f"{domain} training loader is empty: samples={dataset_size}, "
                f"batch_size={batch_size}, drop_last={drop_last}"
            )
        if getattr(loader, "drop_last", None) is not True:
            raise ValueError(f"{domain} paired training loader must use drop_last=True")

    def _validate_optimizer(self):
        expected = {
            id(parameter)
            for module in (self.model, self.prototype_banks, self.adversarial_module)
            for parameter in module.parameters()
            if parameter.requires_grad
        }
        actual = [id(parameter) for group in self.optimizer.param_groups for parameter in group["params"]]
        if len(actual) != len(set(actual)):
            raise ValueError("A trainable parameter appears more than once in the optimizer")
        if set(actual) != expected:
            raise ValueError("Optimizer must contain every and only adaptation trainable parameter")

    def refresh_supervision(self, epoch):
        self.supervision = self.refresh_fn(
            self.model,
            self.prototype_banks,
            self.target_feature_loader,
            self.target_sample_ids,
            epoch=epoch,
            num_classes=self.config.num_classes,
            fresh_weight=self.config.fresh_pseudo_label_weight,
            previous=self.supervision,
        )
        if self.config.au_alignment_enabled and self.config.au_alignment_objective == "source_class_prototype":
            self.source_au_bank = refresh_source_au_prototypes(
                self.model, self.source_prototype_loader, self.device,
                num_classes=self.config.num_classes,
                tau_mask=self.config.au_alignment_tau_mask,
                n_eff_min=self.config.au_alignment_prototype_n_eff_min,
                epsilon=self.config.au_alignment_epsilon,
                epsilon_weight=self.config.au_alignment_epsilon_weight,
                epoch=epoch, step=self.global_step,
            )
            LOGGER.info("source AU prototypes refreshed: epoch=%d samples=%d valid=%d/%d seconds=%.1f", epoch,
                        self.source_au_bank["sample_count"], int(self.source_au_bank["valid"].sum()),
                        self.source_au_bank["valid"].numel(), self.source_au_bank["refresh_seconds"])
        return self.supervision

    def train_step(self, source_batch, target_batch):
        if self.supervision is None:
            raise RuntimeError("Target supervision must be refreshed before training")
        needs_au = self.config.au_mode != "off" or self.config.au_alignment_enabled
        if not needs_au:
            source_images, source_labels = source_batch[:2]
            target_images, sample_ids = target_batch
            source_au = target_au = None
        else:
            source_images, source_labels, source_au = source_batch[:3]
            target_images, sample_ids, target_au = target_batch
        if needs_au:
            source_spatial_valid = source_au.get(
                "spatial_valid", source_au["landmark_valid"]
            )
            target_spatial_valid = target_au.get(
                "spatial_valid", target_au["landmark_valid"]
            )
            source_heatmap_valid = source_au.get(
                "heatmap_valid", torch.ones_like(source_au["landmark_valid"])
            )
            target_heatmap_valid = target_au.get(
                "heatmap_valid", torch.ones_like(target_au["landmark_valid"])
            )
            au_metadata_metrics = {
                "au_source_missing_ratio": float((~source_au["au_valid"]).float().mean()),
                "au_target_missing_ratio": float((~target_au["au_valid"]).float().mean()),
                "au_source_landmark_missing_ratio": float(
                    (~source_au["landmark_valid"]).float().mean()
                ),
                "au_target_landmark_missing_ratio": float(
                    (~target_au["landmark_valid"]).float().mean()
                ),
                "au_source_heatmap_missing_ratio": float(
                    (~source_heatmap_valid).float().mean()
                ),
                "au_target_heatmap_missing_ratio": float(
                    (~target_heatmap_valid).float().mean()
                ),
                "au_source_spatial_missing_ratio": float(
                    (~source_spatial_valid).float().mean()
                ),
                "au_target_spatial_missing_ratio": float(
                    (~target_spatial_valid).float().mean()
                ),
            }
        else:
            source_spatial_valid = target_spatial_valid = None
            au_metadata_metrics = {}
        if self.config.au_mode == "off":
            guidance = None
            guidance_metrics = {}
        else:
            source_p, target_p = source_au["au"], target_au["au"]
            shuffled = 0
            if self.config.au_mode == "dynamic_shuffled":
                source_p, source_changed = shuffle_valid_au(source_p, source_au["au_valid"])
                target_p, target_changed = shuffle_valid_au(target_p, target_au["au_valid"])
                shuffled = source_changed + target_changed
            valid_pairs = (
                source_au["au_valid"]
                & target_au["au_valid"]
                & source_spatial_valid[:, None]
                & target_spatial_valid[:, None]
            )
            guidance = compute_guidance(
                target_p,
                source_p,
                target_au["mask"],
                source_au["mask"],
                valid_pairs,
            ).to(self.device)
            guidance_metrics = {
                "au_nonzero_pair_ratio": float(valid_pairs.any(dim=1).float().mean()),
                "au_shuffled_ratio": shuffled / (2 * source_au["au_valid"].numel()),
                "au_g_mean": float(guidance.mean()),
                "au_g_std": float(guidance.std()),
            }
        alignment_source_au, alignment_target_au = source_au, target_au
        alignment_shuffle_metrics = {}
        if self.config.au_alignment_enabled and self.config.au_alignment_mode == "shuffled":
            source_p, source_changed = shuffle_valid_au(
                source_au["au"],
                source_au["au_valid"],
                generator=self._alignment_shuffle_generator,
            )
            target_p, target_changed = shuffle_valid_au(
                target_au["au"],
                target_au["au_valid"],
                generator=self._alignment_shuffle_generator,
            )
            alignment_source_au = {**source_au, "au": source_p}
            alignment_target_au = {**target_au, "au": target_p}
            valid_rows = int(source_au["au_valid"].sum() + target_au["au_valid"].sum())
            alignment_shuffle_metrics["au_alignment_shuffled_ratio"] = (
                (source_changed + target_changed) / valid_rows if valid_rows else 0.0
            )
        if len(source_images) != len(target_images):
            raise ValueError("Paired source and target batches must have the same size")
        pseudo_labels, trusted_mask, sample_weights = self.supervision.lookup(list(sample_ids))
        source_images = source_images.to(self.device)
        source_labels = source_labels.to(self.device)
        target_images = target_images.to(self.device)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=self.config.amp
        ):
            features = (
                self.model.forward_features(source_images, target_images)
                if guidance is None
                else self.model.forward_features(source_images, target_images, guidance)
            )
            losses = compute_prototype_losses(
                features,
                self.prototype_banks,
                source_labels,
                pseudo_labels,
                trusted_mask,
                num_classes=self.config.num_classes,
                sample_weights=sample_weights,
            )
            adversarial_loss = self.adversarial_module(
                features.source_features, features.target_features
            )
            if not isinstance(adversarial_loss, torch.Tensor) or adversarial_loss.ndim:
                raise TypeError("Adversarial module must return one scalar loss tensor")
            loss_in = losses.l_s + losses.l_t
            loss_cross = (
                self.config.alpha * losses.l_t2s
                + self.config.beta * losses.l_s2t
                + self.config.gamma * adversarial_loss
            )
            alignment = None
            class_metrics = {}
            if self.config.au_alignment_enabled:
                if features.source_native_tokens is None or features.target_native_tokens is None:
                    raise RuntimeError("AU alignment requires source and target native tokens")
                if self.config.au_alignment_objective == "source_class_prototype":
                    if self.source_au_bank is None:
                        raise RuntimeError("Source AU prototypes must be refreshed before training")
                    loss_local, class_metrics = compute_class_au_loss(
                        features.target_native_tokens, alignment_target_au,
                        pseudo_labels, trusted_mask, self.source_au_bank,
                        tau_mask=self.config.au_alignment_tau_mask,
                        q_c=self.config.au_alignment_q_c,
                        epsilon=self.config.au_alignment_epsilon,
                    )
                else:
                    alignment = compute_au_alignment(
                        features.source_native_tokens, features.target_native_tokens,
                        alignment_source_au, alignment_target_au,
                        tau_mask=self.config.au_alignment_tau_mask,
                        n_eff_min=self.config.au_alignment_n_eff_min,
                        q_c=self.config.au_alignment_q_c,
                        epsilon=self.config.au_alignment_epsilon,
                        epsilon_weight=self.config.au_alignment_epsilon_weight,
                    )
                    loss_local = alignment.loss
            else:
                loss_local = loss_in * 0
            weighted_local = (
                (self.config.au_alignment_eta_class if self.config.au_alignment_objective == "source_class_prototype" else self.config.au_alignment_eta) * loss_local
                if self.config.au_alignment_enabled
                else loss_local
            )
            total = loss_in + loss_cross + weighted_local

        if self.config.amp:
            self.scaler.scale(total).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total.backward()
            self.optimizer.step()
        self.global_step += 1
        alignment_metrics = {}
        if class_metrics:
            alignment_metrics = {
                "loss_au_class": float(loss_local.detach()),
                "loss_au_class_weighted": float(weighted_local.detach()),
                "au_class_weight_sum": class_metrics["weight_sum"],
                "au_class_pair_count": class_metrics["pair_count"],
                "au_class_sample_coverage": class_metrics["sample_coverage"],
                **{f"au_class_contribution_{i}": value for i, value in enumerate(class_metrics["class_contribution"])},
                **{f"au_class_loss_{i}": value for i, value in enumerate(class_metrics["class_loss"])},
                **{f"au_class_numerator_{i}": value for i, value in enumerate(class_metrics["class_numerators"])},
            }
        if alignment is not None:
            alignment_metrics = {
                "loss_local": float(loss_local.detach()),
                "loss_local_weighted": float(weighted_local.detach()),
                "au_alignment_valid_count": float(alignment.valid_aus.sum()),
                "au_alignment_has_loss": float(alignment.valid_aus.any()),
            }
            for index in range(12):
                alignment_metrics[f"au_alignment_source_n_eff_{index}"] = float(
                    alignment.source_n_eff[index]
                )
                alignment_metrics[f"au_alignment_target_n_eff_{index}"] = float(
                    alignment.target_n_eff[index]
                )
                alignment_metrics[f"au_alignment_source_weight_{index}"] = float(
                    alignment.source_weight_sums[index]
                )
                alignment_metrics[f"au_alignment_target_weight_{index}"] = float(
                    alignment.target_weight_sums[index]
                )
                alignment_metrics[f"au_alignment_centroid_distance_{index}"] = float(
                    alignment.distances[index]
                )
                alignment_metrics[f"au_alignment_loss_component_{index}"] = float(
                    alignment.loss_components[index]
                )
        return {
            "loss_total": float(total.detach()),
            "loss_in": float(loss_in.detach()),
            "loss_cross": float(loss_cross.detach()),
            "loss_s": float(losses.l_s.detach()),
            "loss_t": float(losses.l_t.detach()),
            "loss_t2s": float(losses.l_t2s.detach()),
            "loss_s2t": float(losses.l_s2t.detach()),
            "loss_ad": float(adversarial_loss.detach()),
            "num_trusted": losses.num_trusted,
            "trusted_ratio": losses.num_trusted / len(source_images),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            **getattr(self.adversarial_module, "last_metrics", {}),
            **au_metadata_metrics,
            **guidance_metrics,
            **alignment_shuffle_metrics,
            **alignment_metrics,
            **getattr(getattr(self.model, "bcs_block1", None), "last_guidance_metrics", {}),
        }

    def train_epoch(self, *, progress=False):
        self.model.train()
        self.prototype_banks.train()
        self.adversarial_module.train()
        source_iterator = iter(self.source_loader)
        totals = {}
        steps = 0
        dataset_class_counts = [0] * self.config.num_classes
        source_datasets = getattr(
            self.source_loader.dataset, "datasets", [self.source_loader.dataset]
        )
        for dataset in source_datasets:
            if not hasattr(dataset, "samples"):
                continue
            for sample in dataset.samples:
                dataset_class_counts[sample["label"]] += 1
        sampled_class_counts = [0] * self.config.num_classes
        unique_samples = [set() for _ in range(self.config.num_classes)]
        for target_batch in self.target_loader:
            try:
                source_batch = next(source_iterator)
            except StopIteration:
                source_iterator = iter(self.source_loader)
                source_batch = next(source_iterator)
            source_labels = source_batch[1].tolist()
            needs_au = self.config.au_mode != "off" or self.config.au_alignment_enabled
            expected_size = 4 if needs_au else 3
            source_ids = source_batch[-1] if len(source_batch) == expected_size else None
            for index, label in enumerate(source_labels):
                sampled_class_counts[label] += 1
                if source_ids is not None:
                    unique_samples[label].add(source_ids[index])
            metrics = self.train_step(source_batch, target_batch)
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
            steps += 1
            if progress:
                completed = int(30 * steps / len(self.target_loader))
                bar = "=" * completed + "." * (30 - completed)
                sys.stdout.write(
                    f"\rEpoch {self.completed_epoch + 1}/{self.config.max_epochs} "
                    f"[{bar}] {steps}/{len(self.target_loader)} "
                    f"loss={totals['loss_total'] / steps:.4f}"
                )
                sys.stdout.flush()
        if progress:
            sys.stdout.write("\n")
        result = {name: value / steps for name, value in totals.items()} | {"steps": steps}
        if self.source_au_bank is not None:
            bank = self.source_au_bank
            result.update(
                au_class_valid_count=int(bank["valid"].sum()),
                au_class_n_eff=bank["n_eff"].tolist(),
                au_class_weight_sums=bank["weight_sums"].tolist(),
                au_class_mean_weights=bank["mean_weights"].tolist(),
                au_class_refresh_epoch=bank["epoch"],
                au_class_refresh_step=bank["step"],
                au_class_source_count=bank["sample_count"],
                au_class_refresh_seconds=bank["refresh_seconds"],
            )
            total_numerator = sum(totals.get(f"au_class_numerator_{i}", 0.0) for i in range(self.config.num_classes))
            for index in range(self.config.num_classes):
                result[f"au_class_epoch_contribution_{index}"] = (
                    totals.get(f"au_class_numerator_{index}", 0.0) / total_numerator
                    if total_numerator else 0.0
                )
        result.update(
            source_dataset_class_counts=dataset_class_counts,
            source_sampled_class_counts=sampled_class_counts,
            source_unique_samples_per_class=[len(samples) for samples in unique_samples],
            trusted_pseudo_label_counts=[
                int(
                    (
                        self.supervision.trusted_mask
                        & self.supervision.pseudo_labels.eq(index)
                    ).sum()
                )
                for index in range(self.config.num_classes)
            ],
        )
        component_names = [f"au_alignment_loss_component_{index}" for index in range(12)]
        if any(name in totals for name in component_names):
            component_total = sum(totals.get(name, 0.0) for name in component_names)
            for index in range(12):
                result[f"au_alignment_contribution_{index}"] = (
                    totals.get(f"au_alignment_loss_component_{index}", 0.0)
                    / component_total
                    if component_total
                    else 0.0
                )
        return result

    def run(self, on_epoch_end=None, *, progress=False, stop_epoch=None):
        stop_epoch = self.config.max_epochs if stop_epoch is None else stop_epoch
        if type(stop_epoch) is not int or not self.completed_epoch <= stop_epoch <= self.config.max_epochs:
            raise ValueError("stop_epoch must be between completed_epoch and max_epochs")
        if self.supervision is None:
            LOGGER.info("Refreshing target supervision at epoch 0")
            self.refresh_supervision(0)
        self._finish_pending_boundary()
        history = []
        for epoch in range(self.completed_epoch + 1, stop_epoch + 1):
            metrics = self.train_epoch(progress=progress)
            self.scheduler.step()
            self.completed_epoch = epoch
            if epoch % self.config.kmeans_interval == 0 and epoch < self.config.max_epochs:
                self.refresh_supervision(epoch)
            self.boundary_completed = epoch not in self.config.str_epochs
            self.save_checkpoint(boundary_snapshot=epoch in self.config.str_epochs)
            if epoch in self.config.str_epochs:
                self._finish_pending_boundary()
            row = {"epoch": epoch, **metrics}
            history.append(row)
            if on_epoch_end is not None:
                on_epoch_end(row)
        return history

    def _round_id(self, epoch):
        return self.config.str_epochs.index(epoch) + 1

    @staticmethod
    def _transaction_status(transaction):
        if transaction is None:
            return "absent"
        return transaction["status"] if isinstance(transaction, dict) else transaction.status

    @staticmethod
    def _loader_generator_state(loader):
        generator = getattr(loader, "generator", None)
        return generator.get_state() if generator is not None else None

    @staticmethod
    def _restore_loader_generator(loader, state):
        generator = getattr(loader, "generator", None)
        if generator is not None and state is not None:
            generator.set_state(state.cpu())

    def _finish_pending_boundary(self):
        if self.completed_epoch == 0 or self.completed_epoch not in self.config.str_epochs:
            self.boundary_completed = True
            self._restore_source_loader()
            return
        round_id = self._round_id(self.completed_epoch)
        transaction = self.str_service.get_transaction(round_id)
        status = self._transaction_status(transaction)
        if self.boundary_completed:
            if status != "completed":
                raise RuntimeError(
                    "Inconsistent boundary/STR state: "
                    f"epoch={self.completed_epoch}, expected_round_id={round_id}, "
                    f"boundary=completed, transaction={status}"
                )
            self._restore_source_loader()
            return
        if status == "absent":
            transaction = self.str_service.create_transaction(
                round_id=round_id,
                epoch=self.completed_epoch,
                checkpoint_path=str(self._boundary_checkpoint_path()),
            )
            status = self._transaction_status(transaction)
        if status == "in_progress":
            transaction = self.str_service.run(transaction, self.model)
            status = self._transaction_status(transaction)
        if status != "completed":
            raise RuntimeError(
                f"STR round {round_id} for epoch {self.completed_epoch} did not complete"
            )
        self.source_loader = self.str_service.rebuild_source_loader(
            transaction, source_transform=self.source_transform
        )
        self._validate_loader(self.source_loader, "source")
        self.boundary_completed = True
        self.save_checkpoint()

    def _restore_source_loader(self):
        """After resume, rebuild the source loader from the latest completed STR round."""
        if self._source_restored:
            return
        self._source_restored = True
        if self.str_service is not None:
            passed = [e for e in self.config.str_epochs if e <= self.completed_epoch]
            for epoch in reversed(passed):
                transaction = self.str_service.get_transaction(self._round_id(epoch))
                if self._transaction_status(transaction) == "completed":
                    self.source_loader = self.str_service.rebuild_source_loader(
                        transaction, source_transform=self.source_transform
                    )
                    self._validate_loader(self.source_loader, "source")
                    break
        self._restore_loader_generator(self.source_loader, self._source_generator_state)
        self._source_generator_state = None

    def state_dict(self):
        if self.supervision is None:
            raise RuntimeError("Cannot checkpoint before target supervision exists")
        return {
            "schema_version": ADAPTATION_CHECKPOINT_VERSION,
            "completed_epoch": self.completed_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "prototype_state_dict": self.prototype_banks.state_dict(),
            "adversarial_state_dict": self.adversarial_module.state_dict(),
            "adversarial_config": self.adversarial_module.config(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "target_supervision": self.supervision.state_dict(),
            "source_au_bank": self.source_au_bank,
            "source_prototype_manifest_identity": sha256(self.source_prototype_manifest) if self.source_prototype_manifest else None,
            "target_sample_ids": self.target_sample_ids,
            "config": asdict(self.config),
            "class_mapping": list(CLASSES[: self.config.num_classes]),
            "feature_dim": self.prototype_banks.source_prototypes.shape[1],
            "source_checkpoint": self.source_checkpoint,
            "au_cache_identity": (
                {
                    "source": sha256(self.source_au_cache),
                    "target": sha256(self.target_au_cache),
                }
                if self.config.au_mode != "off" or self.config.au_alignment_enabled
                else None
            ),
            "spatial_cache_identity": (
                {
                    "source": spatial_cache_identity(self.source_spatial_cache),
                    "target": spatial_cache_identity(self.target_spatial_cache),
                }
                if self.config.au_spatial_mode == "heatmap"
                else None
            ),
            "boundary_completed": self.boundary_completed,
            "expected_str_round_id": (
                self._round_id(self.completed_epoch)
                if self.completed_epoch in self.config.str_epochs
                else None
            ),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "source_loader_generator_state": self._loader_generator_state(self.source_loader),
            "target_loader_generator_state": self._loader_generator_state(self.target_loader),
            "alignment_shuffle_generator_state": self._alignment_shuffle_generator.get_state(),
        }

    def _boundary_checkpoint_path(self):
        return self.checkpoint_path.with_name(
            f"{self.checkpoint_path.stem}.epoch-{self.completed_epoch}.boundary"
            f"{self.checkpoint_path.suffix}"
        )

    @staticmethod
    def _atomic_save(state, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    def save_checkpoint(self, *, boundary_snapshot=False):
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state = self.state_dict()
        if boundary_snapshot:
            # Snapshot first: a crash in between must never leave a transaction without it.
            self._atomic_save(state, self._boundary_checkpoint_path())
        self._atomic_save(state, self.checkpoint_path)

    def load_checkpoint(self):
        paths = [self.checkpoint_path] if self.checkpoint_path.exists() else []
        paths.extend(
            self.checkpoint_path.parent.glob(
                f"{self.checkpoint_path.stem}.epoch-*.boundary{self.checkpoint_path.suffix}"
            )
        )
        if not paths:
            raise FileNotFoundError(f"No adaptation checkpoint found for {self.checkpoint_path}")
        states = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
        state = max(states, key=lambda candidate: candidate.get("completed_epoch", -1))
        if state.get("schema_version") not in {3, ADAPTATION_CHECKPOINT_VERSION}:
            raise ValueError("Unsupported adaptation checkpoint schema")
        if state["schema_version"] == 3 and self.config.au_alignment_objective != "batch_centroid":
            raise ValueError("Old checkpoint has no source AU prototype bank")
        if state.get("target_sample_ids") != self.target_sample_ids:
            raise ValueError("Saved target sample_ids differ from the adaptation dataset")
        saved_config = dict(state.get("config", {}))
        saved_config.setdefault("au_mode", "off")
        saved_config.setdefault("au_g_scale", 1.0)
        saved_config.setdefault("au_lambda_learning_rate", 0.01)
        saved_config.setdefault("au_alignment_enabled", False)
        saved_config.setdefault("seed", 42)
        saved_config.setdefault("au_alignment_mode", "normal")
        saved_config.setdefault("au_alignment_objective", "batch_centroid")
        saved_config.setdefault("au_alignment_prototype_n_eff_min", None)
        saved_config.setdefault("au_alignment_eta_class", None)
        saved_config.setdefault("au_alignment_tau_mask", None)
        saved_config.setdefault("au_alignment_n_eff_min", None)
        saved_config.setdefault("au_alignment_q_c", None)
        saved_config.setdefault("au_alignment_epsilon", 1.0e-8)
        saved_config.setdefault("au_alignment_epsilon_weight", 1.0e-8)
        saved_config.setdefault("au_alignment_r_target", 0.1)
        saved_config.setdefault("au_alignment_eta", None)
        saved_config.setdefault("au_spatial_mode", "landmark")
        saved_config.setdefault("au_spatial_peak_threshold", 0.8)
        saved_config.setdefault("source_sampling_mode", "random")
        saved_config.setdefault("source_sampling_replacement", True)
        saved_config.setdefault("fresh_pseudo_label_weight", 1.0)
        if saved_config != asdict(self.config):
            raise ValueError("Saved adaptation configuration differs from the current run")
        if state.get("source_prototype_manifest_identity") != (sha256(self.source_prototype_manifest) if self.source_prototype_manifest else None):
            raise ValueError("Saved source prototype manifest differs from this run")
        bank = state.get("source_au_bank")
        if self.config.au_alignment_enabled and self.config.au_alignment_objective == "source_class_prototype":
            expected = (self.config.num_classes, 12)
            fields = ("prototypes", "valid", "n_eff", "weight_sums", "mean_weights", "sample_count", "refresh_seconds", "epoch", "step")
            if not isinstance(bank, dict) or any(name not in bank for name in fields) or bank["prototypes"].shape != (*expected, 768) or any(bank[name].shape != expected for name in ("valid", "n_eff", "weight_sums", "mean_weights")):
                raise ValueError("Invalid source AU prototype snapshot")
            if bank["epoch"] != state["target_supervision"]["epoch"] or bank["step"] > state["global_step"]:
                raise ValueError("Source AU prototype snapshot is inconsistent")
        expected_au_identity = (
            {
                "source": sha256(self.source_au_cache),
                "target": sha256(self.target_au_cache),
            }
            if self.config.au_mode != "off" or self.config.au_alignment_enabled
            else None
        )
        if (
            state.get("boundary_completed")
            and state.get("au_cache_identity") != expected_au_identity
        ):
            raise ValueError("Saved AU caches differ from the current run")
        expected_spatial_identity = (
            {
                "source": spatial_cache_identity(self.source_spatial_cache),
                "target": spatial_cache_identity(self.target_spatial_cache),
            }
            if self.config.au_spatial_mode == "heatmap"
            else None
        )
        if (
            state.get("boundary_completed")
            and state.get("spatial_cache_identity") != expected_spatial_identity
        ):
            raise ValueError("Saved spatial caches differ from the current run")
        if state.get("class_mapping") != list(CLASSES[: self.config.num_classes]):
            raise ValueError("Saved class mapping differs from the current run")
        if state.get("feature_dim") != self.prototype_banks.source_prototypes.shape[1]:
            raise ValueError("Saved feature dimension differs from the current model")
        if state.get("adversarial_config") != self.adversarial_module.config():
            raise ValueError("Saved adversarial configuration differs from the current run")
        self.model.load_state_dict(state["model_state_dict"])
        self.prototype_banks.load_state_dict(state["prototype_state_dict"])
        self.adversarial_module.load_state_dict(state["adversarial_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        if self.scaler is not None and state["scaler_state_dict"] is not None:
            self.scaler.load_state_dict(state["scaler_state_dict"])
        self.supervision = TargetSupervision.from_state_dict(
            state["target_supervision"], self.target_sample_ids
        )
        self.source_au_bank = bank
        self.completed_epoch = state["completed_epoch"]
        self.global_step = state["global_step"]
        self.boundary_completed = state["boundary_completed"]
        self._source_restored = False
        self._source_generator_state = (
            state["source_loader_generator_state"] if self.boundary_completed else None
        )
        self._restore_loader_generator(self.source_loader, self._source_generator_state)
        self._restore_loader_generator(
            self.target_loader, state["target_loader_generator_state"]
        )
        alignment_rng_state = state.get("alignment_shuffle_generator_state")
        if self.config.au_alignment_mode == "shuffled" and alignment_rng_state is None:
            raise ValueError("Checkpoint is missing AU alignment shuffle RNG state")
        if alignment_rng_state is not None:
            self._alignment_shuffle_generator.set_state(alignment_rng_state.cpu())
        random.setstate(state["python_rng_state"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if torch.cuda.is_available() and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng_state"]])
        return state
