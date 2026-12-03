from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from PIL import Image, ImageDraw

from dataset import CanonicalVoxelDataset, collate_sparse_targets
from model import OmniMeshCore, image_backbone_provenance



def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    """Publish a small live-training snapshot without exposing a partial JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _save_training_preview(batch: dict[str, Any], output: Path) -> tuple[Path | None, str | None, int]:
    """Save the actual augmented input views from the first object in this batch."""
    images = batch.get("image")
    if not torch.is_tensor(images) or images.ndim != 5 or images.shape[0] == 0:
        return None, None, 0
    view_count = int(images.shape[1])
    view_mask = batch.get("view_mask")
    if torch.is_tensor(view_mask) and view_mask.shape[:2] == images.shape[:2]:
        view_count = max(1, int(view_mask[0].sum().detach().cpu().item()))
    view_count = max(1, min(view_count, int(images.shape[1])))
    sample_ids = batch.get("sample_id")
    sample_id = str(sample_ids[0]) if isinstance(sample_ids, (list, tuple)) and sample_ids else "first-batch-object"

    # One CPU copy per epoch, not per optimizer step. Training images are RGB in [0,1].
    cpu_images = images[0, :view_count].detach().float().clamp(0, 1).cpu()
    thumbs: list[Image.Image] = []
    for tensor in cpu_images:
        array = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        thumbs.append(Image.fromarray(array, mode="RGB"))

    canvas_size = 448
    canvas = Image.new("RGB", (canvas_size, canvas_size), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    if len(thumbs) == 1:
        canvas.paste(thumbs[0].resize((canvas_size, canvas_size), Image.Resampling.LANCZOS), (0, 0))
    else:
        cell = canvas_size // 2
        for index, thumb in enumerate(thumbs[:4]):
            x = (index % 2) * cell
            y = (index // 2) * cell
            canvas.paste(thumb.resize((cell - 4, cell - 4), Image.Resampling.LANCZOS), (x + 2, y + 2))
            draw.rectangle((x + 2, y + 2, x + cell - 3, y + cell - 3), outline=(74, 74, 74), width=1)

    preview_path = output.with_name(f"{output.stem}_live_view.jpg")
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(preview_path, format="JPEG", quality=78, optimize=True)
    return preview_path, sample_id[:180], view_count


def configured_default_image_backbone() -> str:
    """Use native until a paired real-photo validation ablation selects a backbone."""
    config_path = Path(__file__).with_name("encoder_defaults.json")
    if not config_path.is_file():
        return "native"
    try:
        import json
        config = json.loads(config_path.read_text(encoding="utf-8"))
        value = str(config.get("default_backbone", "native"))
        return value if value in {"native", "dinov2_small_hf"} else "native"
    except Exception:
        return "native"


def _sample_weighted_mean(per_sample: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
    weights = sample_weight.reshape(-1).to(dtype=per_sample.dtype).clamp_min(0.0)
    return (per_sample * weights).sum() / weights.sum().clamp_min(1e-6)


def _weighted_per_sample(value: torch.Tensor, weight: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
    weight = weight.expand_as(value)
    reduce_dims = tuple(range(1, value.ndim))
    denominator = weight.sum(dim=reduce_dims).clamp_min(1e-6)
    per_sample = (value * weight).sum(dim=reduce_dims) / denominator
    return _sample_weighted_mean(per_sample, sample_weight)


def occupancy_losses(
    logits: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor,
    sample_weight: torch.Tensor,
    dice_weight: float = 0.5,
    max_positive_weight: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Confidence-weighted BCE with per-example class balancing and soft Dice.

    This prevents the large empty-space fraction in 64^3 volumes from making an
    all-empty prediction an easy local minimum. Fully masked samples contribute 0.
    """
    target = target.clamp(0.0, 1.0)
    confidence = confidence.clamp(0.0, 1.0)
    reduce_dims = tuple(range(1, target.ndim))

    positive_mass = (target * confidence).sum(dim=reduce_dims)
    negative_mass = ((1.0 - target) * confidence).sum(dim=reduce_dims)
    positive_weight = (negative_mass / positive_mass.clamp_min(1.0)).clamp(1.0, max_positive_weight)
    positive_weight = positive_weight.view(-1, *([1] * (target.ndim - 1)))

    bce_map = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=positive_weight
    )
    bce_loss = _weighted_per_sample(bce_map, confidence, sample_weight)

    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * target * confidence).sum(dim=reduce_dims)
    prediction_mass = (probabilities * confidence).sum(dim=reduce_dims)
    target_mass = (target * confidence).sum(dim=reduce_dims)
    dice_per_sample = 1.0 - (2.0 * intersection + 1.0) / (prediction_mass + target_mass + 1.0)
    dice_loss = _sample_weighted_mean(dice_per_sample, sample_weight)
    return bce_loss + dice_weight * dice_loss, bce_loss, dice_loss


def _sparse_negative_indices(positive_flat: torch.Tensor, total_voxels: int, count: int) -> torch.Tensor:
    """Sample empty-space indices without materializing a dense target volume."""
    device = positive_flat.device
    if count <= 0:
        return torch.empty((0,), dtype=torch.long, device=device)
    positive_mask = torch.zeros((total_voxels,), dtype=torch.bool, device=device)
    positive_mask[positive_flat] = True
    negative_total = total_voxels - int(positive_flat.numel())
    if count >= negative_total:
        return torch.nonzero(~positive_mask, as_tuple=False).reshape(-1)

    collected: list[torch.Tensor] = []
    selected = torch.zeros((total_voxels,), dtype=torch.bool, device=device)
    remaining = count
    for _ in range(8):
        if remaining <= 0:
            break
        pool_size = min(max(remaining * 4, 1024), max(total_voxels, 1))
        candidates = torch.randint(total_voxels, (pool_size,), device=device)
        valid = candidates[(~positive_mask[candidates]) & (~selected[candidates])]
        if valid.numel():
            valid = torch.unique(valid)
            take = valid[:remaining]
            selected[take] = True
            collected.append(take)
            remaining -= int(take.numel())
    if remaining > 0:
        # Exact fallback is rare: it handles high-occupancy shapes and unusually
        # unlucky rejection samples while still avoiding replacement duplicates.
        all_negative = torch.nonzero((~positive_mask) & (~selected), as_tuple=False).reshape(-1)
        if all_negative.numel():
            take = all_negative[:remaining]
            collected.append(take)
    if not collected:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.cat(collected, dim=0)[:count]


def _near_surface_negative_indices(
    anchor_flat: torch.Tensor, positive_flat: torch.Tensor, resolution: int, count: int, radius: int = 3,
) -> torch.Tensor:
    """Hard negatives: empty voxels within `radius` voxels of the surface.

    Uniformly sampled empty space is almost always far from the object, so a
    network can score well on it while producing bloated/blurry shells. These
    samples sit exactly where the reconstructed surface is decided.
    """
    device = anchor_flat.device
    if count <= 0 or anchor_flat.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=device)
    total_voxels = resolution ** 3
    pick = anchor_flat[torch.randint(anchor_flat.numel(), (count * 2,), device=device)]
    z = pick // (resolution ** 2)
    y = (pick // resolution) % resolution
    x = pick % resolution
    offsets = torch.randint(-radius, radius + 1, (count * 2, 3), device=device)
    z = (z + offsets[:, 0]).clamp(0, resolution - 1)
    y = (y + offsets[:, 1]).clamp(0, resolution - 1)
    x = (x + offsets[:, 2]).clamp(0, resolution - 1)
    flat = z * (resolution ** 2) + y * resolution + x
    positive_mask = torch.zeros((total_voxels,), dtype=torch.bool, device=device)
    positive_mask[positive_flat] = True
    flat = torch.unique(flat[~positive_mask[flat]])
    if flat.numel() > count:
        flat = flat[torch.randperm(flat.numel(), device=device)[:count]]
    return flat


def sparse_targets_loss_for_batch(
    prediction: dict[str, torch.Tensor],
    target: dict[str, Any],
    occupancy_dice_weight: float = 0.5,
    collect_metrics: bool = True,
    stage: str = "mixed",
    max_points_per_object: int = 65536,
    negative_ratio: int = 2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss for sparse 128^3 targets without expanding all target channels.

    Occupancy BCE/Dice uses all or a capped sample of occupied coordinates plus
    a sampled empty-space set. Surface attributes/normals are supervised only
    at authored surface coordinates with per-channel confidence masks.
    """
    if "sparse_occupancy_coords" not in target:
        raise ValueError("sparse target loss requires sparse_occupancy_coords")
    # Loss maths must run in fp32: under fp16 autocast (e.g. Colab T4) sums of
    # tens of thousands of probabilities overflow the fp16 range (65504).
    logits = prediction["occupancy_logits"].float()
    batch_size, _, depth, height, width = logits.shape
    if depth != height or height != width:
        raise ValueError("sparse target loss expects cubic occupancy logits")
    resolution = depth
    total_voxels = resolution ** 3
    sample_weight = target["sample_weight"].to(device=logits.device, dtype=torch.float32).reshape(-1)
    occupancy_conf = target["sparse_confidence_occupancy"].to(device=logits.device, dtype=torch.float32).reshape(-1)

    occupancy_bce_samples: list[torch.Tensor] = []
    occupancy_dice_samples: list[torch.Tensor] = []
    coarse_target = torch.zeros((batch_size, 1, 64, 64, 64), device=logits.device, dtype=torch.float32) if "coarse_occupancy_logits" in prediction else None
    for index in range(batch_size):
        coords = target["sparse_occupancy_coords"][index].to(device=logits.device, dtype=torch.long)
        if coords.numel() == 0:
            raise ValueError(f"Sparse target sample {index} contains no occupied voxels")
        positive_flat = torch.unique(coords[:, 0] * (resolution ** 2) + coords[:, 1] * resolution + coords[:, 2])
        positive_total = int(positive_flat.numel())
        if positive_total > max_points_per_object:
            choice = torch.randperm(positive_total, device=logits.device)[:max_points_per_object]
            positive_sample = positive_flat[choice]
        else:
            positive_sample = positive_flat
        negative_total = max(0, total_voxels - positive_total)
        negative_count = min(negative_total, max(4096, int(positive_sample.numel()) * negative_ratio), max_points_per_object)
        negative_sample = _sparse_negative_indices(positive_flat, total_voxels, negative_count)
        flat_logits = logits[index, 0].reshape(-1)
        positive_logits = flat_logits[positive_sample]
        negative_logits = flat_logits[negative_sample] if negative_sample.numel() else flat_logits.new_empty((0,))
        positive_bce = F.softplus(-positive_logits).mean()
        negative_bce = F.softplus(negative_logits).mean() if negative_logits.numel() else positive_bce.new_zeros(())
        # Extra hard negatives next to the surface (used for BCE only; the Dice
        # estimate below must keep its uniform, unbiased negative sample).
        surface_anchor = target["sparse_surface_coords"][index].to(device=logits.device, dtype=torch.long) if "sparse_surface_coords" in target else coords
        if surface_anchor.numel() == 0:
            surface_anchor = coords
        anchor_flat = torch.unique(surface_anchor[:, 0] * (resolution ** 2) + surface_anchor[:, 1] * resolution + surface_anchor[:, 2])
        near_count = min(negative_total, max(2048, int(positive_sample.numel())), 32768)
        near_sample = _near_surface_negative_indices(anchor_flat, positive_flat, resolution, near_count)
        if near_sample.numel():
            near_bce = F.softplus(flat_logits[near_sample]).mean()
            negative_bce = near_bce if not negative_logits.numel() else 0.5 * (negative_bce + near_bce)
        confidence = occupancy_conf[index].clamp(0.0, 1.0)
        occupancy_bce_samples.append(0.5 * (positive_bce + negative_bce) * confidence)

        positive_probability = torch.sigmoid(positive_logits).sum() * (positive_total / max(1, int(positive_logits.numel())))
        negative_probability = (torch.sigmoid(negative_logits).sum() * (negative_total / max(1, int(negative_logits.numel())))) if negative_logits.numel() else positive_probability.new_zeros(())
        dice = 1.0 - (2.0 * positive_probability + 1.0) / (positive_probability + negative_probability + positive_total + 1.0)
        occupancy_dice_samples.append(dice * confidence)

        if coarse_target is not None:
            coarse_coords = torch.unique(coords // 2, dim=0)
            if coarse_coords.numel():
                coarse_target[index, 0, coarse_coords[:, 0], coarse_coords[:, 1], coarse_coords[:, 2]] = 1.0

    occupancy_bce_per = torch.stack(occupancy_bce_samples)
    occupancy_dice_per = torch.stack(occupancy_dice_samples)
    occupancy_bce = _sample_weighted_mean(occupancy_bce_per, sample_weight)
    occupancy_dice = _sample_weighted_mean(occupancy_dice_per, sample_weight)
    occupancy_loss = occupancy_bce + occupancy_dice_weight * occupancy_dice

    def surface_attribute_loss(prediction_key: str, values_key: str, confidence_key: str, mode: str = "l1") -> torch.Tensor:
        per_sample: list[torch.Tensor] = []
        for index in range(batch_size):
            coords = target["sparse_surface_coords"][index].to(device=logits.device, dtype=torch.long)
            if coords.numel() == 0:
                per_sample.append(logits.new_zeros(()))
                continue
            if coords.shape[0] > max_points_per_object:
                sample_indices = torch.randperm(coords.shape[0], device=logits.device)[:max_points_per_object]
                coords = coords[sample_indices]
            else:
                sample_indices = None
            z, y, x = coords.unbind(dim=1)
            pred_values = prediction[prediction_key][index, :, z, y, x].transpose(0, 1).float()
            truth_all = target[values_key][index].to(device=logits.device, dtype=torch.float32)
            conf_all = target[confidence_key][index].to(device=logits.device, dtype=torch.float32).reshape(-1)
            if sample_indices is not None:
                truth = truth_all[sample_indices]
                confidence = conf_all[sample_indices]
            else:
                truth = truth_all
                confidence = conf_all
            confidence = confidence.clamp(0.0, 1.0)
            if confidence.numel() == 0:
                per_sample.append(logits.new_zeros(()))
                continue
            if mode == "normal":
                pred_unit = F.normalize(pred_values, dim=-1, eps=1e-6)
                truth_unit = F.normalize(truth, dim=-1, eps=1e-6)
                point_loss = 1.0 - (pred_unit * truth_unit).sum(dim=-1).clamp(-1.0, 1.0)
            else:
                point_loss = (pred_values - truth).abs().mean(dim=-1)
            per_sample.append((point_loss * confidence).sum() / confidence.sum().clamp_min(1e-6))
        return _sample_weighted_mean(torch.stack(per_sample), sample_weight)

    color_loss = surface_attribute_loss("base_color", "sparse_base_color_values", "sparse_confidence_base_color")
    roughness_loss = surface_attribute_loss("roughness", "sparse_roughness_values", "sparse_confidence_roughness")
    metallic_loss = surface_attribute_loss("metallic", "sparse_metallic_values", "sparse_confidence_metallic")
    opacity_loss = surface_attribute_loss("opacity", "sparse_opacity_values", "sparse_confidence_opacity")
    normal_loss = surface_attribute_loss("normals", "sparse_normal_values", "sparse_confidence_normals", mode="normal")

    def boundary_at_sparse_coords(flat_logits: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Evaluate max(sigmoid(logit))-min(sigmoid(logit)) in 3x3x3 neighborhoods."""
        if coords.numel() == 0:
            return flat_logits.new_empty((0,), dtype=torch.float32)
        z, y, x = coords.unbind(dim=1)
        z_max = z_min = None
        max_logit = flat_logits.new_full((coords.shape[0],), -torch.inf, dtype=torch.float32)
        min_logit = flat_logits.new_full((coords.shape[0],), torch.inf, dtype=torch.float32)
        for dz in (-1, 0, 1):
            nz = (z + dz).clamp(0, resolution - 1)
            for dy in (-1, 0, 1):
                ny = (y + dy).clamp(0, resolution - 1)
                for dx in (-1, 0, 1):
                    nx = (x + dx).clamp(0, resolution - 1)
                    flat_index = nz * (resolution ** 2) + ny * resolution + nx
                    values = flat_logits[flat_index].float()
                    max_logit = torch.maximum(max_logit, values)
                    min_logit = torch.minimum(min_logit, values)
        # Sigmoid is monotonic, so max/min in logit space are equivalent.
        return torch.sigmoid(max_logit) - torch.sigmoid(min_logit)

    surface_boundary_samples: list[torch.Tensor] = []
    for index in range(batch_size):
        surface_coords = target["sparse_surface_coords"][index].to(device=logits.device, dtype=torch.long)
        surface_flat = torch.unique(
            surface_coords[:, 0] * (resolution ** 2) + surface_coords[:, 1] * resolution + surface_coords[:, 2]
        ) if surface_coords.numel() else torch.empty((0,), dtype=torch.long, device=logits.device)
        positive_total = int(surface_flat.numel())
        if positive_total > max_points_per_object:
            positive_choice = torch.randperm(positive_total, device=logits.device)[:max_points_per_object]
            positive_sample = surface_flat[positive_choice]
        else:
            positive_sample = surface_flat
        negative_total = total_voxels - positive_total
        negative_count = min(negative_total, max(4096, int(positive_sample.numel()) * negative_ratio), max_points_per_object)
        negative_sample = _sparse_negative_indices(surface_flat, total_voxels, negative_count)
        flat_logits = logits[index, 0].reshape(-1)
        surface_sum = logits.new_zeros((), dtype=torch.float32)
        if positive_sample.numel():
            z = positive_sample // (resolution ** 2)
            y = (positive_sample // resolution) % resolution
            x = positive_sample % resolution
            positive_coords = torch.stack((z, y, x), dim=1)
            positive_boundary = boundary_at_sparse_coords(flat_logits, positive_coords)
            surface_sum = (1.0 - positive_boundary).abs().mean() * positive_total
        if negative_sample.numel():
            z = negative_sample // (resolution ** 2)
            y = (negative_sample // resolution) % resolution
            x = negative_sample % resolution
            negative_coords = torch.stack((z, y, x), dim=1)
            negative_boundary = boundary_at_sparse_coords(flat_logits, negative_coords)
            surface_sum = surface_sum + negative_boundary.abs().mean() * negative_total
        confidence = occupancy_conf[index].clamp(0.0, 1.0)
        surface_boundary_samples.append((surface_sum / max(1, total_voxels)) * confidence)
    surface_loss = _sample_weighted_mean(torch.stack(surface_boundary_samples), sample_weight)

    coarse_aux_loss = logits.new_zeros(())
    if coarse_target is not None:
        coarse_confidence = occupancy_conf.view(batch_size, 1, 1, 1, 1).expand_as(coarse_target)
        coarse_aux_loss, _, _ = occupancy_losses(
            prediction["coarse_occupancy_logits"], coarse_target, coarse_confidence,
            sample_weight, dice_weight=occupancy_dice_weight,
        )

    stage_weights = STAGE_LOSS_WEIGHTS.get(stage)
    if stage_weights is None:
        raise ValueError(f"Unknown training stage: {stage}")
    occ_w = stage_weights["occupancy"]
    color_w = stage_weights["base_color"]
    rough_w = stage_weights["roughness"]
    metal_w = stage_weights["metallic"]
    opacity_w = stage_weights["opacity"]
    normal_w = stage_weights["normals"]
    surface_w = stage_weights["surface"]
    total = (occ_w * occupancy_loss + color_w * color_loss + rough_w * roughness_loss
             + metal_w * metallic_loss + opacity_w * opacity_loss + normal_w * normal_loss
             + surface_w * surface_loss + 0.25 * coarse_aux_loss)
    metrics = {}
    if collect_metrics:
        metrics = {
            "total": float(total.detach().cpu()),
            "occupancy": float(occupancy_loss.detach().cpu()),
            "occupancy_bce": float(occupancy_bce.detach().cpu()),
            "occupancy_dice": float(occupancy_dice.detach().cpu()),
            "base_color": float(color_loss.detach().cpu()),
            "roughness": float(roughness_loss.detach().cpu()),
            "metallic": float(metallic_loss.detach().cpu()),
            "opacity": float(opacity_loss.detach().cpu()),
            "normals": float(normal_loss.detach().cpu()),
            "surface": float(surface_loss.detach().cpu()),
            "coarse_aux": float(coarse_aux_loss.detach().cpu()),
        }
    return total, metrics


def batch_iou_sparse(prediction_logits: torch.Tensor, sparse_target: dict[str, Any]) -> torch.Tensor:
    """Exact occupancy IoU from sparse target coordinates and dense predictions."""
    batch_size, _, depth, height, width = prediction_logits.shape
    total_voxels = depth * height * width
    scores = []
    with torch.no_grad():
        for index in range(batch_size):
            coords = sparse_target["sparse_occupancy_coords"][index].to(device=prediction_logits.device, dtype=torch.long)
            target_flat = torch.zeros((total_voxels,), dtype=torch.bool, device=prediction_logits.device)
            if coords.numel():
                target_indices = coords[:, 0] * (height * width) + coords[:, 1] * width + coords[:, 2]
                target_flat[target_indices] = True
            predicted_flat = torch.sigmoid(prediction_logits[index, 0]).reshape(-1) >= 0.5
            intersection = (predicted_flat & target_flat).sum().float()
            union = (predicted_flat | target_flat).sum().float().clamp_min(1.0)
            scores.append(intersection / union)
    return torch.stack(scores).mean()


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Transfer pinned batches asynchronously when CUDA is active."""
    non_blocking = device.type == "cuda"
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=non_blocking)
        elif isinstance(value, list) and value and all(torch.is_tensor(item) for item in value):
            moved[key] = [item.to(device, non_blocking=non_blocking) for item in value]
        else:
            moved[key] = value
    return moved


class CUDAPrefetcher:
    """Move the next pinned batch on a side stream while the GPU computes."""

    def __init__(self, loader, device: torch.device):
        self._iterator = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.next_batch: dict[str, Any] | None = None
        self._preload()

    def __iter__(self):
        return self

    def _preload(self) -> None:
        try:
            host_batch = next(self._iterator)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = move_batch_to_device(host_batch, self.device)

    def __next__(self) -> dict[str, Any]:
        if self.next_batch is None:
            raise StopIteration
        current_stream = torch.cuda.current_stream(self.device)
        current_stream.wait_stream(self.stream)
        batch = self.next_batch
        for value in batch.values():
            if torch.is_tensor(value) and value.is_cuda:
                value.record_stream(current_stream)
            elif isinstance(value, list):
                for item in value:
                    if torch.is_tensor(item) and item.is_cuda:
                        item.record_stream(current_stream)
        self._preload()
        return batch


def iter_device_batches(loader, device: torch.device):
    """Use a CUDA side-stream prefetcher only when pinned CUDA transfers apply."""
    if device.type == "cuda" and getattr(loader, "num_workers", 0) > 0:
        return CUDAPrefetcher(loader, device)
    return (move_batch_to_device(batch, device) for batch in loader)


def _seed_data_worker(worker_id: int) -> None:
    """Avoid each data worker starting a large intra-op thread pool."""
    del worker_id
    torch.set_num_threads(1)
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_adamw(parameter_groups: list[dict[str, Any]], device: torch.device, backend: str):
    """Choose fused AdamW on CUDA, with deterministic fallbacks."""
    if backend == "auto":
        candidates = ["fused", "foreach", "standard"] if device.type == "cuda" else ["standard"]
    else:
        candidates = [backend]
    errors: list[str] = []
    for candidate in candidates:
        try:
            kwargs: dict[str, Any] = {"weight_decay": 0.01}
            if candidate == "fused":
                kwargs["fused"] = True
            elif candidate == "foreach":
                kwargs["foreach"] = True
            optimizer = torch.optim.AdamW(parameter_groups, **kwargs)
            return optimizer, candidate
        except (TypeError, RuntimeError, ValueError) as exc:
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError("Could not construct AdamW optimizer. " + " | ".join(errors))


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    """Update EMA tensors in batched foreach kernels instead of many tiny launches."""
    with torch.no_grad():
        ema_parameters = list(ema_model.parameters())
        model_parameters = list(model.parameters())
        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(ema_parameters, model_parameters, 1.0 - decay)
        else:
            for ema_parameter, parameter in zip(ema_parameters, model_parameters):
                ema_parameter.mul_(decay).add_(parameter, alpha=1.0 - decay)

        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def assert_finite_loss(loss: torch.Tensor, message: str) -> None:
    """Check losses without forcing a CPU/GPU synchronization on every step."""
    finite = torch.isfinite(loss)
    if loss.device.type == "cuda" and hasattr(torch, "_assert_async"):
        torch._assert_async(finite, message)
    elif not bool(finite):
        raise RuntimeError(message)


def convert_conv3d_weights_to_channels_last(model: torch.nn.Module) -> None:
    """Convert only 5D Conv3d weights; Module.to(channels_last_3d) rejects Conv2d weights."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.weight.data = module.weight.data.contiguous(memory_format=torch.channels_last_3d)


def configure_cuda_performance(device: torch.device, *, tf32: bool, cudnn_benchmark: bool) -> None:
    """Enable safe NVIDIA fast paths while leaving CPU behavior unchanged."""
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    # Keep all SDPA backends available: FlashAttention for bf16/fp16 transformer
    # blocks, memory-efficient attention as fallback, math as the final safety
    # net. Defaults are similar, but making it explicit survives user env vars.
    for name in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_math_sdp", "enable_cudnn_sdp"):
        setter = getattr(torch.backends.cuda, name, None)
        if setter is not None:
            try:
                setter(True)
            except Exception:  # noqa: BLE001 - backend availability differs by build
                pass
    for name in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction"):
        if hasattr(torch.backends.cuda.matmul, name):
            setattr(torch.backends.cuda.matmul, name, True)
    # Math-SDPA can use reduced-precision reductions in bf16/fp16 on tensor cores.
    if hasattr(torch.backends.cuda, "allow_fp16_bf16_reduction_math_sdp"):
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)


def query_nvidia_smi(device_index: int) -> dict[str, float]:
    """Read a best-effort point-in-time GPU snapshot; training works without NVML."""
    if shutil.which("nvidia-smi") is None:
        return {}
    try:
        result = subprocess.run(
            [
                "nvidia-smi", f"--id={device_index}",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True, capture_output=True, text=True, timeout=2,
        )
        fields = [part.strip() for part in result.stdout.strip().split(",")]
        if len(fields) != 4:
            return {}
        return {
            "gpu_utilization_pct_snapshot": float(fields[0]),
            "gpu_memory_used_mb": float(fields[1]),
            "gpu_memory_total_mb": float(fields[2]),
            "gpu_temperature_c_snapshot": float(fields[3]),
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


STAGE_LOSS_WEIGHTS = {
    # Coefficients used directly by loss_for_batch; the dashboard reads the same recipe.
    "geometry_pretrain": {"occupancy": 1.0, "base_color": 0.0, "roughness": 0.0, "metallic": 0.0, "opacity": 0.0, "normals": 0.35, "surface": 0.25},
    "pbr_refine": {"occupancy": 0.35, "base_color": 1.0, "roughness": 0.30, "metallic": 0.20, "opacity": 0.30, "normals": 0.20, "surface": 0.15},
    "teacher_distill": {"occupancy": 1.0, "base_color": 0.45, "roughness": 0.15, "metallic": 0.10, "opacity": 0.15, "normals": 0.35, "surface": 0.20},
    "real_photo_finetune": {"occupancy": 0.75, "base_color": 0.60, "roughness": 0.20, "metallic": 0.15, "opacity": 0.20, "normals": 0.30, "surface": 0.20},
    "mixed": {"occupancy": 1.0, "base_color": 1.0, "roughness": 0.25, "metallic": 0.20, "opacity": 0.25, "normals": 0.50, "surface": 0.25},
}

LOSS_DISPLAY_NAMES = {
    "occupancy": "Occupancy BCE + Dice",
    "base_color": "Base color",
    "roughness": "Roughness",
    "metallic": "Metallic",
    "opacity": "Opacity",
    "normals": "Surface normals",
    "surface": "Surface boundary",
    "coarse_aux": "Coarse occupancy auxiliary",
}

def active_loss_descriptions(stage: str, occupancy_dice_weight: float, resolution: int = 64) -> list[dict[str, Any]]:
    """Describe the exact active objective terms for the live training dashboard."""
    if stage not in STAGE_LOSS_WEIGHTS:
        raise ValueError(f"Unknown training stage: {stage}")
    recipe = STAGE_LOSS_WEIGHTS[stage]
    items = []
    for key, weight in recipe.items():
        if weight <= 0:
            continue
        detail = (
            f"BCE + {float(occupancy_dice_weight):g} × Dice; coefficient in total loss: {weight:g}"
            if key == "occupancy" else f"coefficient in total loss: {weight:g}"
        )
        items.append({"key": key, "name": LOSS_DISPLAY_NAMES[key], "weight": weight, "detail": detail})
    if resolution == 128:
        items.append({"key": "coarse_aux", "name": LOSS_DISPLAY_NAMES["coarse_aux"], "weight": 0.25, "detail": "coefficient in total loss: 0.25"})
    return items


def loss_for_batch(
    prediction: dict[str, torch.Tensor],
    target: dict[str, Any],
    occupancy_dice_weight: float = 0.5,
    collect_metrics: bool = True,
    stage: str = "mixed",
) -> tuple[torch.Tensor, dict[str, float]]:
    if "sparse_occupancy_coords" in target:
        return sparse_targets_loss_for_batch(
            prediction, target, occupancy_dice_weight=occupancy_dice_weight,
            collect_metrics=collect_metrics, stage=stage,
        )
    occupancy = target["occupancy"].clamp(0, 1)
    occupied = occupancy > 0.5
    sample_weight = target["sample_weight"]

    occupancy_loss, occupancy_bce, occupancy_dice = occupancy_losses(
        prediction["occupancy_logits"], occupancy,
        target["confidence_occupancy"], sample_weight,
        dice_weight=occupancy_dice_weight,
    )

    surface_material_weight = occupied.float() * target["confidence_materials"]
    color_weight = occupied.float() * target.get("confidence_base_color", target["confidence_materials"])
    roughness_weight = occupied.float() * target.get("confidence_roughness", target["confidence_materials"])
    metallic_weight = occupied.float() * target.get("confidence_metallic", target["confidence_materials"])
    opacity_weight = occupied.float() * target.get("confidence_opacity", target["confidence_materials"])
    color_loss = _weighted_per_sample((prediction["base_color"] - target["base_color"]).abs(), color_weight, sample_weight)
    roughness_loss = _weighted_per_sample((prediction["roughness"] - target["roughness"]).abs(), roughness_weight, sample_weight)
    metallic_loss = _weighted_per_sample((prediction["metallic"] - target["metallic"]).abs(), metallic_weight, sample_weight)
    opacity_loss = _weighted_per_sample((prediction["opacity"] - target["opacity"]).abs(), opacity_weight, sample_weight)

    pred_normals = F.normalize(prediction["normals"], dim=1, eps=1e-6)
    target_normals = F.normalize(target["normals"], dim=1, eps=1e-6)
    normal_map = 1.0 - (pred_normals * target_normals).sum(dim=1, keepdim=True).clamp(-1, 1)
    normal_weight = occupied.float() * target["confidence_normals"]
    normal_loss = _weighted_per_sample(normal_map, normal_weight, sample_weight)

    # Auxiliary coarse supervision for the 64^3 stage of the sparse 128^3
    # decoder. Max pooling preserves thin occupied regions while confidence is
    # averaged, so the coarse model learns global shape before local refinement.
    coarse_aux_loss = torch.zeros((), dtype=occupancy.dtype, device=occupancy.device)
    if "coarse_occupancy_logits" in prediction and occupancy.shape[-1] == 128:
        coarse_target = F.max_pool3d(occupancy, kernel_size=2, stride=2)
        coarse_confidence = F.avg_pool3d(target["confidence_occupancy"], kernel_size=2, stride=2)
        coarse_aux_loss, _, _ = occupancy_losses(
            prediction["coarse_occupancy_logits"], coarse_target,
            coarse_confidence, sample_weight, dice_weight=occupancy_dice_weight,
        )

    # Differentiable local boundary term: match the soft occupancy transition
    # band to a surface mask. This supplements (does not replace) Chamfer eval.
    surface_loss = torch.zeros((), dtype=occupancy.dtype, device=occupancy.device)
    if "surface_mask" in target:
        probabilities = torch.sigmoid(prediction["occupancy_logits"])
        local_max = F.max_pool3d(probabilities, kernel_size=3, stride=1, padding=1)
        local_min = -F.max_pool3d(-probabilities, kernel_size=3, stride=1, padding=1)
        predicted_boundary = (local_max - local_min).clamp(0.0, 1.0)
        surface_target = target["surface_mask"].clamp(0.0, 1.0)
        surface_confidence = target["confidence_occupancy"]
        surface_loss = _weighted_per_sample((predicted_boundary - surface_target).abs(), surface_confidence, sample_weight)

    stage_weights = STAGE_LOSS_WEIGHTS.get(stage)
    if stage_weights is None:
        raise ValueError(f"Unknown training stage: {stage}")
    occ_w = stage_weights["occupancy"]
    color_w = stage_weights["base_color"]
    rough_w = stage_weights["roughness"]
    metal_w = stage_weights["metallic"]
    opacity_w = stage_weights["opacity"]
    normal_w = stage_weights["normals"]
    surface_w = stage_weights["surface"]
    total = (
        occ_w * occupancy_loss
        + color_w * color_loss
        + rough_w * roughness_loss
        + metal_w * metallic_loss
        + opacity_w * opacity_loss
        + normal_w * normal_loss
        + surface_w * surface_loss
        + (0.25 * coarse_aux_loss if "coarse_occupancy_logits" in prediction else 0.0)
    )
    # Converting CUDA tensors to Python floats synchronizes GPU and CPU. The
    # training/evaluation loops do not need per-component diagnostics on every
    # batch, so make that synchronization opt-in. Unit tests and ad-hoc
    # diagnostics keep the detailed metrics by using the default True.
    parts = {}
    if collect_metrics:
        parts = {
            "total": float(total.detach().cpu()),
            "occupancy": float(occupancy_loss.detach().cpu()),
            "occupancy_bce": float(occupancy_bce.detach().cpu()),
            "occupancy_dice": float(occupancy_dice.detach().cpu()),
            "base_color": float(color_loss.detach().cpu()),
            "roughness": float(roughness_loss.detach().cpu()),
            "metallic": float(metallic_loss.detach().cpu()),
            "opacity": float(opacity_loss.detach().cpu()),
            "normals": float(normal_loss.detach().cpu()),
            "surface": float(surface_loss.detach().cpu()),
            "coarse_aux": float(coarse_aux_loss.detach().cpu()),
        }
    return total, parts


def batch_iou(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = torch.sigmoid(prediction) >= 0.5
    truth = target >= 0.5
    intersection = (pred & truth).sum(dim=(1, 2, 3, 4)).float()
    union = (pred | truth).sum(dim=(1, 2, 3, 4)).float().clamp_min(1.0)
    return (intersection / union).mean().detach()


def assert_split_disjoint(data_root: Path) -> None:
    split_ids: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        manifest = data_root / split / "manifest.jsonl"
        if not manifest.is_file():
            if split == "test":
                continue
            raise FileNotFoundError(f"Missing {split}/manifest.jsonl")
        ids: set[str] = set()
        for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            import json
            row = json.loads(line)
            object_id = str(row.get("object_id", "")).strip()
            if not object_id:
                raise ValueError(f"{manifest}:{line_number}: missing object_id")
            ids.add(object_id)
        if not ids:
            raise ValueError(f"{manifest} contains no objects")
        split_ids[split] = ids
    names = list(split_ids)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = split_ids[left] & split_ids[right]
            if overlap:
                example = ", ".join(sorted(overlap)[:10])
                raise ValueError(f"Object leakage between {left} and {right} split: {example}")


def atomic_torch_save(payload: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def limit_object_groups(dataset: CanonicalVoxelDataset, maximum: int, seed: int, label: str) -> int:
    """Select a reproducible object-level subset without splitting view groups."""
    if maximum < 0:
        raise ValueError(f"{label} must be >= 0")
    if maximum == 0 or len(dataset) <= maximum:
        return len(dataset)
    if not getattr(dataset, "groups", None):
        # Legacy one-row-per-object NPZ datasets use one file per sample.
        indices = list(range(len(dataset.legacy_files)))
        indices.sort(key=lambda i: hashlib.sha256(f"{seed}:{dataset.legacy_files[i].stem}".encode()).hexdigest())
        dataset.legacy_files = [dataset.legacy_files[i] for i in indices[:maximum]]
        return len(dataset)
    groups = list(dataset.groups)
    groups.sort(key=lambda group: hashlib.sha256(
        f"{seed}:{group[0].get('object_id', group[0].get('sample_id', ''))}".encode("utf-8")
    ).hexdigest())
    dataset.groups = groups[:maximum]
    return len(dataset)



def build_sparse_refinement_mask(batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
    """Downsample and dilate high-resolution target surfaces for sparse refinement.

    Only used during training. Validation/inference must derive active cells
    from the model's own coarse prediction, never from ground-truth surfaces.
    """
    if "sparse_surface_coords" in batch:
        surface_coords = batch["sparse_surface_coords"]
        if not isinstance(surface_coords, list):
            return None
        device = surface_coords[0].device if surface_coords else torch.device("cpu")
        coarse = torch.zeros((len(surface_coords), 1, 64, 64, 64), dtype=torch.float32, device=device)
        for index, coords in enumerate(surface_coords):
            if coords.numel() == 0:
                continue
            coarse_coords = torch.unique(coords.long() // 2, dim=0)
            coarse[index, 0, coarse_coords[:, 0], coarse_coords[:, 1], coarse_coords[:, 2]] = 1.0
        # One-cell dilation supplies a local context ring around the known surface.
        return F.max_pool3d(coarse, kernel_size=3, stride=1, padding=1) > 0
    surface = batch.get("surface_mask")
    if surface is None or surface.ndim != 5 or surface.shape[-3:] != (128, 128, 128):
        return None
    coarse = F.max_pool3d(surface.float(), kernel_size=2, stride=2)
    return F.max_pool3d(coarse, kernel_size=3, stride=1, padding=1) > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the single OMNIMESH student network with confidence-masked labels")
    parser.add_argument("--data", type=Path, required=True, help="Dataset root containing train/, validation/, and optionally test/")
    parser.add_argument("--output", type=Path, default=Path("models/omnim_core/core.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=4, help="CPU data-loader workers; start with 4 and tune to storage/CPU")
    parser.add_argument("--prefetch-factor", type=int, default=4, help="Batches prefetched per worker; active only when workers > 0")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Optimizer updates once per this many micro-batches")
    parser.add_argument("--optimizer-backend", choices=("auto", "fused", "foreach", "standard"), default="auto")
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=False, help="Compile the single-GPU training model (first batches are slower while compiling)")
    parser.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"), default="default")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True, help="Allow TF32 matmul/convolution on supported NVIDIA GPUs")
    parser.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True, help="Benchmark fixed-shape CUDA convolution kernels")
    parser.add_argument("--channels-last-3d", action=argparse.BooleanOptionalAction, default=True, help="Use channels_last_3d memory layout for 3D convolutions on CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None, help="Resume same stage including optimizer/scheduler state")
    parser.add_argument("--resume-weights-only", type=Path, default=None, help="Initialize a new stage from a previous stage's model weights; optimizer/scheduler restart")
    parser.add_argument("--stage", choices=("geometry_pretrain", "pbr_refine", "teacher_distill", "real_photo_finetune", "mixed"), default="mixed")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Debug only; 0 means no limit")
    parser.add_argument("--max-duration-minutes", type=float, default=0.0, help="Optional wall-clock budget; stops cleanly after an epoch and saves a resumable state; 0 means unlimited")
    parser.add_argument("--max-train-objects", type=int, default=0, help="Deterministic object-level subset for scaling experiments; 0 means all")
    parser.add_argument("--max-validation-objects", type=int, default=0, help="Optional deterministic validation subset; 0 means all")
    parser.add_argument("--occupancy-dice-weight", type=float, default=0.5)
    parser.add_argument("--scheduler", choices=("cosine", "none"), default="cosine")
    parser.add_argument("--max-views", type=int, default=4, help="Maximum object views aggregated per training example")
    parser.add_argument("--sparse-refine-max-cells", type=int, default=32768, help="Maximum active coarse surface cells refined per object at 128^3")
    parser.add_argument("--image-backbone", choices=("native", "dinov2_small_hf", "dinov2_vits14"), default=configured_default_image_backbone(), help="Use the Apache-2.0 facebook/dinov2-small pretrained backbone, native baseline, or legacy license-gated timm weights")
    parser.add_argument("--latent-dim", type=int, default=256, help="Core latent width; use a smaller value only for architecture smoke tests")
    parser.add_argument("--image-layers", type=int, default=6, help="Image Transformer layers")
    parser.add_argument("--image-heads", type=int, default=8, help="Image Transformer attention heads")
    parser.add_argument("--pretrained-backbone", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--acknowledge-dinov2-weight-license-review", action="store_true", help="Acknowledge that the selected DINOv2 checkpoint has conflicting license metadata and has been reviewed for this use")
    parser.add_argument("--freeze-backbone", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--backbone-lr-multiplier", type=float, default=0.1, help="Backbone LR multiplier when --no-freeze-backbone is used")
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--distributed-backend", choices=("auto", "nccl", "gloo"), default="auto", help="torchrun backend; auto selects NCCL for CUDA and Gloo for CPU")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("epochs, batch-size and lr must be positive; workers cannot be negative")
    if args.prefetch_factor < 1 or args.gradient_accumulation_steps < 1:
        parser.error("prefetch-factor and gradient-accumulation-steps must be >= 1")
    if args.max_train_batches < 0 or args.max_train_objects < 0 or args.max_validation_objects < 0 or args.occupancy_dice_weight < 0 or args.max_duration_minutes < 0:
        parser.error("batch/object/time limits and occupancy-dice-weight cannot be negative")
    if args.resume is not None and args.resume_weights_only is not None:
        parser.error("Use either --resume or --resume-weights-only, not both")
    if args.image_backbone == "dinov2_vits14" and args.pretrained_backbone and not args.acknowledge_dinov2_weight_license_review:
        parser.error("The legacy timm DINOv2 checkpoint has conflicting license metadata (model card says Apache-2.0; config.json says CC-BY-NC-4.0). Review the official checkpoint and config license metadata before using this legacy checkpoint, and pass --acknowledge-dinov2-weight-license-review only if the terms permit your use. Prefer --image-backbone dinov2_small_hf for the official facebook/dinov2-small Apache-2.0 model.")
    if not 1 <= args.max_views <= 8:
        parser.error("max-views must be between 1 and 8")
    if not 0.9 <= args.ema_decay < 1.0:
        parser.error("ema-decay must be in [0.9, 1.0)")
    if not 0.0 < args.backbone_lr_multiplier <= 1.0:
        parser.error("backbone-lr-multiplier must be in (0, 1]")
    if args.sparse_refine_max_cells < 1:
        parser.error("sparse-refine-max-cells must be positive")
    if args.latent_dim < 32 or args.image_layers < 1 or args.image_heads < 1 or args.latent_dim % args.image_heads:
        parser.error("latent-dim must be >=32 and divisible by image-heads; image-layers and image-heads must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        if not dist.is_available():
            raise RuntimeError("torch.distributed is not available in this PyTorch build")
        if args.distributed_backend == "auto":
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        else:
            backend = args.distributed_backend
        if backend == "nccl" and not torch.cuda.is_available():
            raise RuntimeError("NCCL requires CUDA; use --distributed-backend gloo for CPU")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")
    is_main_process = rank == 0

    # Different per-rank augmentation RNGs; sampler order remains coordinated.
    rank_seed = args.seed + rank
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    train_dir = args.data / "train"
    val_dir = args.data / "validation"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError("Expected object-level data splits at data/train/ and data/validation/; create them with build_npz_dataset.py")
    assert_split_disjoint(args.data)
    train_set = CanonicalVoxelDataset(train_dir, augment=True, max_views=args.max_views, sparse_targets=True)
    val_set = CanonicalVoxelDataset(val_dir, augment=False, max_views=args.max_views, sparse_targets=True)
    train_object_count = limit_object_groups(train_set, args.max_train_objects, args.seed, "max_train_objects")
    validation_object_count = limit_object_groups(val_set, args.max_validation_objects, args.seed + 1, "max_validation_objects")
    if train_set.resolution != val_set.resolution:
        raise ValueError(f"Train/validation voxel resolution mismatch: {train_set.resolution} vs {val_set.resolution}")

    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank if distributed else 0)
    else:
        device = torch.device("cpu")
    if device.type == "cpu" and is_main_process:
        print("WARNING: CUDA is unavailable. 3D convolution training on CPU will be very slow, especially at 128^3.", flush=True)
    configure_cuda_performance(device, tf32=args.tf32, cudnn_benchmark=args.cudnn_benchmark)
    if device.type == "cuda" and is_main_process:
        properties = torch.cuda.get_device_properties(device)
        print(
            f"CUDA device={properties.name} | VRAM={properties.total_memory / (1024 ** 3):.1f} GiB | "
            f"BF16={torch.cuda.is_bf16_supported()} | TF32={args.tf32} | "
            f"cuDNN benchmark={args.cudnn_benchmark} | channels_last_3d={args.channels_last_3d}",
            flush=True,
        )
    pin_memory = device.type == "cuda"
    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=False
    ) if distributed else None
    val_sampler = DistributedSampler(
        val_set, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
    ) if distributed else None
    loader_options: dict[str, Any] = {
        "num_workers": args.workers,
        "pin_memory": pin_memory,
        "persistent_workers": args.workers > 0,
        "collate_fn": collate_sparse_targets,
        "worker_init_fn": _seed_data_worker if args.workers > 0 else None,
    }
    if args.workers > 0:
        loader_options["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=(train_sampler is None), sampler=train_sampler,
        **loader_options,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, sampler=val_sampler,
        **loader_options,
    )

    model = OmniMeshCore(
        latent_dim=args.latent_dim,
        image_layers=args.image_layers,
        image_heads=args.image_heads,
        voxel_resolution=train_set.resolution,
        decoder_type="sparse_surface128_v1" if train_set.resolution == 128 else "dense64_v1",
        image_backbone=args.image_backbone,
        pretrained_backbone=(args.image_backbone in {"dinov2_small_hf", "dinov2_vits14"} and args.pretrained_backbone and (not distributed or is_main_process)),
        freeze_backbone=args.freeze_backbone,
        sparse_refine_max_cells=args.sparse_refine_max_cells,
    ).to(device)
    if device.type == "cuda" and args.channels_last_3d:
        convert_conv3d_weights_to_channels_last(model)
    # DDP broadcasts rank-0 parameters/buffers, so only rank 0 needs to fetch
    # pretrained backbone weights; other ranks build the same architecture offline.
    train_model = model
    if distributed:
        if args.torch_compile:
            parser.error("--torch-compile is currently limited to single-GPU runs; use DDP without compile for multi-GPU.")
        train_model = DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
    elif args.torch_compile:
        if not hasattr(torch, "compile"):
            parser.error("--torch-compile requires a PyTorch build with torch.compile")
        train_model = torch.compile(model, mode=args.compile_mode)
        if is_main_process:
            print(f"torch.compile enabled (mode={args.compile_mode}); initial graph compilation adds warm-up time", flush=True)
    backbone_parameters = list(model.dinov2.parameters()) if model.dinov2 is not None else []
    backbone_parameter_ids = {id(parameter) for parameter in backbone_parameters}
    core_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in backbone_parameter_ids
    ]
    parameter_groups = [{"params": core_parameters, "lr": args.lr, "name": "core"}]
    trainable_backbone = [parameter for parameter in backbone_parameters if parameter.requires_grad]
    if trainable_backbone:
        parameter_groups.append({
            "params": trainable_backbone,
            "lr": args.lr * args.backbone_lr_multiplier,
            "name": "image_backbone",
        })
    optimizer, optimizer_backend_used = build_adamw(parameter_groups, device, args.optimizer_backend)
    ema_model = OmniMeshCore(**model.config).to(device)
    if device.type == "cuda" and args.channels_last_3d:
        convert_conv3d_weights_to_channels_last(ema_model)
    ema_model.load_state_dict(model.state_dict(), strict=True)
    ema_model.eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    scheduler = None
    schedule_state = {"time_progress": 0.0}
    if args.scheduler == "cosine":
        # Apply the same cosine factor to each group's own base LR so a low-LR
        # backbone remains lower than the geometry/PBR heads for the whole run.
        def cosine_factor(epoch_index: int) -> float:
            progress = min(max(epoch_index, 0), args.epochs) / max(1, args.epochs)
            # With a wall-clock budget the run usually stops long before --epochs,
            # which would leave the LR high. Follow whichever is further along.
            progress = max(progress, min(schedule_state["time_progress"], 1.0))
            return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_factor)
    use_cuda = device.type == "cuda"
    bf16_supported = bool(use_cuda and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if args.amp == "bf16" or (args.amp == "auto" and bf16_supported) else torch.float16
    amp_enabled = use_cuda and args.amp != "off"
    if args.amp == "bf16" and not bf16_supported:
        raise RuntimeError("--amp bf16 requested, but this GPU/PyTorch build does not support bf16")
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_val = float("inf")
    training_started_at = time.monotonic()
    if args.resume or args.resume_weights_only:
        resume_path = args.resume or args.resume_weights_only
        resume_checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        if resume_checkpoint.get("format") != "omnim-core-student-v1":
            raise ValueError("Unsupported resume checkpoint")
        old_config = dict(resume_checkpoint.get("model_config", {}))
        if "decoder_type" not in old_config:
            old_config["decoder_type"] = "dense128_legacy" if int(old_config.get("voxel_resolution", 64)) == 128 else "dense64_v1"
        old_config.setdefault("sparse_refine_max_cells", 32768)
        structural_keys = set(old_config) | set(model.config)
        structural_keys -= {"freeze_backbone", "pretrained_backbone"}
        old_structure = {key: old_config.get(key) for key in structural_keys}
        new_structure = {key: model.config.get(key) for key in structural_keys}
        if old_structure != new_structure:
            raise ValueError(f"Checkpoint architecture does not match this run: {old_structure} != {new_structure}")
        if args.resume is not None and old_config != model.config:
            raise ValueError("Full resume requires the exact same model config; use --resume-weights-only to change training flags between stages.")
        model.load_state_dict(resume_checkpoint["model_state_dict"], strict=True)
        if args.resume_weights_only:
            ema_model.load_state_dict(model.state_dict(), strict=True)
            print(f"Initialized stage {args.stage} from weights only: {resume_path}", flush=True)
        else:
            old_stage = resume_checkpoint.get("training_stage", "mixed")
            if old_stage != args.stage:
                raise ValueError(f"Full resume must use the same stage ({old_stage}); use --resume-weights-only to start a new stage")
            if "optimizer_state_dict" in resume_checkpoint:
                optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
            if "ema_state_dict" in resume_checkpoint:
                ema_model.load_state_dict(resume_checkpoint["ema_state_dict"], strict=True)
            scheduler_state = resume_checkpoint.get("scheduler_state_dict")
            if scheduler is not None and scheduler_state:
                scheduler.load_state_dict(scheduler_state)
            if "scaler_state_dict" in resume_checkpoint:
                scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
            start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
            best_val = float(resume_checkpoint.get("best_validation_loss", resume_checkpoint.get("validation_loss", best_val)))
    if start_epoch > args.epochs:
        raise ValueError(f"Resume checkpoint is already at epoch {start_epoch - 1}, not below requested --epochs {args.epochs}.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    live_status_path = args.output.with_suffix(".live.json")
    live_preview_path: Path | None = None
    live_sample_id: str | None = None
    live_view_count = 0
    resume_output = args.output.with_name(f"{args.output.stem}.resume{args.output.suffix}")
    history_path = args.output.with_suffix(".history.csv")
    history_mode = "w" if start_epoch == 1 else "a"
    if is_main_process:
        print(
            f"OMNIMESH Core | device={device} | world_size={world_size} | train_samples={len(train_set)} | "
            f"validation_samples={len(val_set)} | resolution={train_set.resolution}^3 | stage={args.stage} | backbone={args.image_backbone} | "
            f"object_caps=(train:{args.max_train_objects or 'all'}, val:{args.max_validation_objects or 'all'}) | "
            f"parameters={sum(p.numel() for p in model.parameters()):,} | "
            f"optimizer={optimizer_backend_used} | batch={args.batch_size}x{args.gradient_accumulation_steps} | "
            f"workers={args.workers} prefetch={args.prefetch_factor if args.workers > 0 else 0} | "
            f"optimizer_checkpoint={resume_output}",
            flush=True,
        )

    history_context = history_path.open(history_mode, encoding="utf-8", newline="") if is_main_process else nullcontext(None)
    with history_context as history_file:
        writer = None
        if is_main_process and history_file is not None:
            writer = csv.DictWriter(history_file, fieldnames=[
                "stage", "epoch", "train_loss", "validation_loss", "validation_iou",
                "learning_rate", "backbone_learning_rate", "epoch_seconds", "train_seconds", "samples_per_second",
                "optimizer_steps", "step_seconds", "gpu_peak_allocated_gb", "gpu_peak_reserved_gb",
                "gpu_utilization_pct_snapshot", "gpu_memory_used_mb", "gpu_memory_total_mb",
                "gpu_temperature_c_snapshot",
            ])
            if history_mode == "w":
                writer.writeheader()
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_started_at = time.monotonic()
            if is_main_process:
                _atomic_json_write(live_status_path, {
                    "status": "training", "stage": args.stage, "active_losses": active_loss_descriptions(args.stage, args.occupancy_dice_weight, train_set.resolution), "epoch": epoch,
                    "epochs": args.epochs, "batch_index": 0,
                    "total_batches": len(train_loader), "last_batch_loss": None,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "device": str(device), "image_backbone": args.image_backbone,
                    "train_samples": len(train_set), "validation_samples": len(val_set),
                    "updated_at": time.time(),
                })
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            train_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            train_batch_count = torch.zeros((), dtype=torch.float64, device=device)
            train_sample_count = 0
            optimizer_steps = 0
            total_train_batches = len(train_loader)
            if args.max_train_batches:
                total_train_batches = min(total_train_batches, args.max_train_batches)
            live_update_interval = max(1, total_train_batches // 30)
            optimizer.zero_grad(set_to_none=True)
            for batch_index, batch in enumerate(iter_device_batches(train_loader, device), 1):
                if batch_index > total_train_batches:
                    break
                window_start = ((batch_index - 1) // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
                current_window_size = min(args.gradient_accumulation_steps, total_train_batches - window_start)
                should_step = (
                    batch_index % args.gradient_accumulation_steps == 0
                    or batch_index == total_train_batches
                )
                sync_context = (
                    train_model.no_sync()
                    if distributed and not should_step else nullcontext()
                )
                with sync_context:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        refinement_mask = build_sparse_refinement_mask(batch)
                        prediction = train_model(
                            batch["image"], camera_angles=batch.get("camera_angles"),
                            view_mask=batch.get("view_mask"), camera_angle_mask=batch.get("camera_angle_mask"),
                            refinement_mask=refinement_mask,
                        )
                        loss, _ = loss_for_batch(
                            prediction, batch, occupancy_dice_weight=args.occupancy_dice_weight,
                            collect_metrics=False, stage=args.stage
                        )
                    assert_finite_loss(loss, f"Non-finite training loss at epoch {epoch}, batch {batch_index}")
                    scaled_loss = loss / current_window_size
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                train_loss_sum += loss.detach().to(torch.float64)
                train_batch_count += 1
                train_sample_count += int(batch["image"].shape[0])

                if is_main_process and (batch_index == 1 or batch_index % live_update_interval == 0 or batch_index == total_train_batches):
                    if batch_index == 1:
                        live_preview_path, live_sample_id, live_view_count = _save_training_preview(batch, args.output)
                    # Snapshot synchronization is intentionally throttled to ~30 updates per epoch.
                    last_batch_loss = float(loss.detach().float().cpu().item())
                    _atomic_json_write(live_status_path, {
                        "status": "training", "stage": args.stage, "active_losses": active_loss_descriptions(args.stage, args.occupancy_dice_weight, train_set.resolution), "epoch": epoch,
                        "epochs": args.epochs, "batch_index": batch_index,
                        "total_batches": total_train_batches,
                        "batch_progress": batch_index / max(1, total_train_batches),
                        "last_batch_loss": last_batch_loss,
                        "running_train_loss": float((train_loss_sum / train_batch_count.clamp_min(1)).detach().cpu().item()),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "backbone_learning_rate": float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else 0.0,
                        "device": str(device), "image_backbone": args.image_backbone,
                        "train_samples": len(train_set), "validation_samples": len(val_set),
                        "sample_id": live_sample_id,
                        "view_count": live_view_count,
                        "preview_file": str(live_preview_path) if live_preview_path else None,
                        "elapsed_epoch_seconds": time.monotonic() - epoch_started_at,
                        "updated_at": time.time(),
                    })

                if should_step:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=(device.type == "cuda"))
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=(device.type == "cuda"))
                        optimizer.step()
                    update_ema(ema_model, model, args.ema_decay)
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1

            train_seconds = time.monotonic() - epoch_started_at
            if is_main_process:
                _atomic_json_write(live_status_path, {
                    "status": "validation", "stage": args.stage, "active_losses": active_loss_descriptions(args.stage, args.occupancy_dice_weight, train_set.resolution), "epoch": epoch,
                    "epochs": args.epochs, "batch_index": total_train_batches,
                    "total_batches": total_train_batches, "batch_progress": 1.0,
                    "sample_id": live_sample_id, "view_count": live_view_count,
                    "preview_file": str(live_preview_path) if live_preview_path else None,
                    "train_seconds": train_seconds, "device": str(device),
                    "image_backbone": args.image_backbone, "updated_at": time.time(),
                })
            ema_model.eval()
            val_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            val_iou_sum = torch.zeros((), dtype=torch.float64, device=device)
            val_sample_count = torch.zeros((), dtype=torch.float64, device=device)
            # Validation draws random voxel samples inside the loss. Fix the RNG so
            # val loss is comparable between epochs (best-checkpoint selection
            # must not be decided by sampling noise); training RNG is restored after.
            fork_devices = [device.index if device.index is not None else 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devices), torch.inference_mode():
                torch.manual_seed(args.seed + 777)
                for batch in iter_device_batches(val_loader, device):
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        prediction = ema_model(
                            batch["image"], camera_angles=batch.get("camera_angles"),
                            view_mask=batch.get("view_mask"), camera_angle_mask=batch.get("camera_angle_mask"),
                        )
                        loss, _ = loss_for_batch(
                            prediction, batch,
                            occupancy_dice_weight=args.occupancy_dice_weight,
                            collect_metrics=False,
                            stage=args.stage,
                        )
                    batch_size = int(batch["image"].shape[0])
                    val_loss_sum += loss.detach().to(torch.float64) * batch_size
                    batch_iou_value = (
                        batch_iou_sparse(prediction["occupancy_logits"], batch)
                        if "sparse_occupancy_coords" in batch
                        else batch_iou(prediction["occupancy_logits"], batch["occupancy"])
                    )
                    val_iou_sum += batch_iou_value.to(torch.float64) * batch_size
                    val_sample_count += batch_size

            # Reduce only once per epoch. This avoids per-batch GPU synchronizations
            # and produces global metrics across all ranks.
            if distributed:
                for statistic in (train_loss_sum, train_batch_count, val_loss_sum, val_iou_sum, val_sample_count):
                    dist.all_reduce(statistic, op=dist.ReduceOp.SUM)
            train_mean = float((train_loss_sum / train_batch_count.clamp_min(1)).cpu()) if train_batch_count.item() else float("inf")
            if val_sample_count.item():
                val_mean = float((val_loss_sum / val_sample_count).cpu())
                iou_mean = float((val_iou_sum / val_sample_count).cpu())
            else:
                val_mean = float("inf")
                iou_mean = float("nan")
            if not np.isfinite(train_mean) or not np.isfinite(val_mean):
                raise RuntimeError("Training or validation produced no finite epoch loss; no checkpoint was written.")

            if scheduler is not None:
                if args.max_duration_minutes > 0:
                    schedule_state["time_progress"] = (time.monotonic() - training_started_at) / (args.max_duration_minutes * 60.0)
                scheduler.step()
            learning_rate = float(optimizer.param_groups[0]["lr"])
            backbone_learning_rate = (
                float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else 0.0
            )
            epoch_seconds = time.monotonic() - epoch_started_at
            samples_per_second = train_sample_count / max(train_seconds, 1e-9)
            step_seconds = train_seconds / max(optimizer_steps, 1)
            gpu_peak_allocated_gb = 0.0
            gpu_peak_reserved_gb = 0.0
            gpu_snapshot: dict[str, float] = {}
            if device.type == "cuda":
                gpu_peak_allocated_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                gpu_peak_reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                if is_main_process:
                    gpu_snapshot = query_nvidia_smi(device.index or 0)
            if is_main_process:
                gpu_text = ""
                if device.type == "cuda":
                    gpu_text = (
                        f" | GPU peak={gpu_peak_allocated_gb:.1f}/{gpu_peak_reserved_gb:.1f} GiB"
                    )
                    if "gpu_utilization_pct_snapshot" in gpu_snapshot:
                        gpu_text += f" | util(snapshot)={gpu_snapshot['gpu_utilization_pct_snapshot']:.0f}%"
                print(
                    f"epoch {epoch:03d}/{args.epochs} | train={train_mean:.5f} | "
                    f"val={val_mean:.5f} | val_IoU={iou_mean:.4f} | "
                    f"lr_core={learning_rate:.3g} | lr_backbone={backbone_learning_rate:.3g} | "
                    f"{samples_per_second:.2f} samples/s | {step_seconds:.2f}s/optimizer-step{gpu_text}", flush=True,
                )
                assert writer is not None and history_file is not None
                writer.writerow({
                    "stage": args.stage, "epoch": epoch, "train_loss": train_mean,
                    "validation_loss": val_mean, "validation_iou": iou_mean,
                    "learning_rate": learning_rate, "backbone_learning_rate": backbone_learning_rate,
                    "epoch_seconds": epoch_seconds, "train_seconds": train_seconds,
                    "samples_per_second": samples_per_second,
                    "optimizer_steps": optimizer_steps, "step_seconds": step_seconds,
                    "gpu_peak_allocated_gb": gpu_peak_allocated_gb,
                    "gpu_peak_reserved_gb": gpu_peak_reserved_gb,
                    **gpu_snapshot,
                })
                history_file.flush()
                _atomic_json_write(live_status_path, {
                    "status": "epoch_complete", "stage": args.stage, "active_losses": active_loss_descriptions(args.stage, args.occupancy_dice_weight, train_set.resolution), "epoch": epoch,
                    "epochs": args.epochs, "batch_index": total_train_batches,
                    "total_batches": total_train_batches, "batch_progress": 1.0,
                    "last_batch_loss": None, "train_loss": train_mean,
                    "validation_loss": val_mean, "validation_iou": iou_mean,
                    "learning_rate": learning_rate, "backbone_learning_rate": backbone_learning_rate,
                    "samples_per_second": samples_per_second, "step_seconds": step_seconds,
                    "gpu_peak_allocated_gb": gpu_peak_allocated_gb,
                    "gpu_peak_reserved_gb": gpu_peak_reserved_gb,
                    "gpu": gpu_snapshot, "sample_id": live_sample_id,
                    "view_count": live_view_count,
                    "preview_file": str(live_preview_path) if live_preview_path else None,
                    "device": str(device), "image_backbone": args.image_backbone,
                    "train_samples": len(train_set), "validation_samples": len(val_set),
                    "epoch_seconds": epoch_seconds, "updated_at": time.time(),
                })

            improved = val_mean < best_val
            if improved:
                best_val = val_mean

            if is_main_process:
                base_payload = {
                    "format": "omnim-core-student-v1",
                    "trained": True,
                    "training_stage": args.stage,
                    "training_recipe_version": "omnim-v0.6-pilot-ready",
                    "model_config": model.config,
                    "epoch": epoch,
                    "validation_loss": val_mean,
                    "best_validation_loss": best_val,
                    "validation_iou": iou_mean,
                    "seed": args.seed,
                    "training_samples": len(train_set),
                    "validation_samples": len(val_set),
                    "training_objects": train_object_count,
                    "validation_objects": validation_object_count,
                    "max_train_objects": args.max_train_objects,
                    "max_validation_objects": args.max_validation_objects,
                    "occupancy_dice_weight": args.occupancy_dice_weight,
                    "ema_decay": args.ema_decay,
                    "image_backbone": args.image_backbone,
                    "image_backbone_provenance": image_backbone_provenance(
                        args.image_backbone,
                        pretrained_backbone=bool(args.image_backbone in {"dinov2_small_hf", "dinov2_vits14"} and args.pretrained_backbone),
                    ),
                    "pretrained_backbone_used": bool(args.image_backbone in {"dinov2_small_hf", "dinov2_vits14"} and args.pretrained_backbone),
                    "dinov2_weight_license_review_acknowledged": bool(args.acknowledge_dinov2_weight_license_review),
                    "voxel_resolution": train_set.resolution,
                    "decoder_type": model.config.get("decoder_type", "dense64_v1"),
                    "production_approved": False,
                    "training_domain": "synthetic_or_manifest_declared",
                }
                # The website consumes the best EMA inference artifact only.
                if improved:
                    inference_payload = {
                        **base_payload,
                        "model_state_dict": ema_model.state_dict(),
                    }
                    atomic_torch_save(inference_payload, args.output)
                    print(f"  saved best inference checkpoint: {args.output}", flush=True)

                # Resume state must pair raw model weights with the optimizer
                # state that updated those exact weights. Save every epoch,
                # even when validation does not improve.
                resume_payload = {
                    **base_payload,
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else {},
                    "scaler_state_dict": scaler.state_dict(),
                }
                atomic_torch_save(resume_payload, resume_output)
                print(f"  saved resumable training state: {resume_output}", flush=True)

            # A duration budget is checked only at epoch boundaries, so all
            # ranks finish the same epoch and never leave DDP collectives hanging.
            if args.max_duration_minutes > 0:
                stop_flag = torch.tensor(
                    [int((time.monotonic() - training_started_at) >= args.max_duration_minutes * 60.0)],
                    dtype=torch.int32, device=device,
                )
                if distributed:
                    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                if int(stop_flag.item()) > 0:
                    if is_main_process:
                        elapsed_minutes = (time.monotonic() - training_started_at) / 60.0
                        print(
                            f"Reached --max-duration-minutes={args.max_duration_minutes:g} after epoch {epoch} "
                            f"({elapsed_minutes:.1f} min). Resume from {resume_output} to continue.",
                            flush=True,
                        )
                    break

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    if is_main_process:
        _atomic_json_write(live_status_path, {
            "status": "completed", "stage": args.stage, "active_losses": active_loss_descriptions(args.stage, args.occupancy_dice_weight, train_set.resolution), "epoch": min(args.epochs, start_epoch - 1 + (epoch - start_epoch + 1 if "epoch" in locals() else 0)),
            "epochs": args.epochs, "device": str(device),
            "sample_id": live_sample_id, "view_count": live_view_count,
            "preview_file": str(live_preview_path) if live_preview_path else None,
            "updated_at": time.time(),
        })
        print("Training finished. Evaluate on the untouched test/ split before enabling production inference.")


if __name__ == "__main__":
    main()
