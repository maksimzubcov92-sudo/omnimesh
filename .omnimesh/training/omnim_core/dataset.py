from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate


SPARSE_VARIABLE_KEYS = {
    "sparse_occupancy_coords", "sparse_surface_coords",
    "sparse_base_color_values", "sparse_roughness_values",
    "sparse_metallic_values", "sparse_opacity_values", "sparse_normal_values",
    "sparse_confidence_base_color", "sparse_confidence_roughness",
    "sparse_confidence_metallic", "sparse_confidence_opacity",
    "sparse_confidence_normals",
}

def collate_sparse_targets(samples: list[dict[str, torch.Tensor]]) -> dict[str, Any]:
    """Stack tensors, pad views only to the longest item in this batch, and
    keep variable-length sparse coordinates as lists.

    Older code padded every object to ``max_views`` inside ``__getitem__``.
    With the default batch size of one that made the visual backbone process
    duplicated images (often 4x) even when only one view had been sampled.
    Padding in the collator preserves rectangular batches without that waste.
    """
    if not samples:
        return {}

    max_batch_views = max(int(sample["image"].shape[0]) for sample in samples)
    view_keys = {"image", "camera_angles", "camera_angle_mask", "view_mask"}
    padded_samples: list[dict[str, torch.Tensor]] = []
    for sample in samples:
        item = dict(sample)
        current_views = int(item["image"].shape[0])
        pad_views = max_batch_views - current_views
        if pad_views:
            for key in view_keys:
                value = item[key]
                padding = value.new_zeros((pad_views, *value.shape[1:]))
                item[key] = torch.cat((value, padding), dim=0)
        padded_samples.append(item)

    result: dict[str, Any] = {}
    for key in padded_samples[0]:
        values = [sample[key] for sample in padded_samples]
        if key in SPARSE_VARIABLE_KEYS:
            result[key] = values
        else:
            result[key] = default_collate(values)
    return result


class CanonicalVoxelDataset(Dataset):
    """Object-level dataset supporting aligned single/multi-view images.

    New `object_canonical` manifests share one orientation-invariant target across
    views and carry camera azimuth/elevation. Legacy rows remain single-view samples.
    Sparse 128^3 NPZ targets can either be expanded for evaluation/export or kept
    as coordinate/value lists for memory-efficient training.
    """

    def __init__(
        self,
        root: Path,
        augment: bool = False,
        max_views: int = 4,
        sparse_targets: bool = False,
        camera_pose_dropout: float = 0.5,
    ):
        self.root = root.resolve()
        self.augment = bool(augment)
        if not 0.0 <= float(camera_pose_dropout) <= 1.0:
            raise ValueError("camera_pose_dropout must be in [0, 1]")
        # Probability (training only) of hiding ALL camera angles of an example.
        # Real user photos arrive without a known pose, so the network must also
        # learn to reconstruct without the camera-angle hint.
        self.camera_pose_dropout = float(camera_pose_dropout)
        self.max_views = max(1, int(max_views))
        self.sparse_targets = bool(sparse_targets)
        manifest_path = self.root / "manifest.jsonl"
        self.records: list[dict[str, Any]] = []
        self.groups: list[list[dict[str, Any]]] = []
        self.legacy_files: list[Path] = []
        self.resolution = 64
        if manifest_path.is_file():
            for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    row = json.loads(line)
                    row["_line"] = line_number
                    self.records.append(row)
            if not self.records:
                raise FileNotFoundError(f"No sample rows in {manifest_path}")
            canonical_groups: dict[str, list[dict[str, Any]]] = {}
            for row in self.records:
                if row.get("target_frame") == "object_canonical":
                    canonical_groups.setdefault(str(row["object_id"]), []).append(row)
                else:
                    self.groups.append([row])
            self.groups.extend(canonical_groups[key] for key in sorted(canonical_groups))
            first_target = self._safe_path(str(self.groups[0][0]["target"]))
            self.resolution = self._target_resolution(first_target)
        else:
            self.legacy_files = sorted(self.root.rglob("*.npz"))
            if not self.legacy_files:
                raise FileNotFoundError(f"No manifest.jsonl or NPZ samples found under {self.root}")
            self.resolution = self._target_resolution(self.legacy_files[0])

    @staticmethod
    def _target_resolution(path: Path) -> int:
        with np.load(path, allow_pickle=False) as data:
            if "resolution" in data.files:
                return int(np.asarray(data["resolution"]).reshape(-1)[0])
            if "occupancy" in data.files:
                return int(np.asarray(data["occupancy"]).shape[0])
            if "occupancy_coords" in data.files and "grid_resolution" in data.files:
                return int(np.asarray(data["grid_resolution"]).reshape(-1)[0])
        raise ValueError(f"Cannot determine voxel resolution from {path}")

    def __len__(self) -> int:
        return len(self.groups) if self.groups else len(self.legacy_files)

    def object_ids(self) -> set[str]:
        if self.groups:
            return {str(group[0].get("object_id", "")) for group in self.groups if group[0].get("object_id")}
        return set()

    def _safe_path(self, relative: str) -> Path:
        candidate = (self.root / relative).resolve()
        if self.root not in candidate.parents:
            raise ValueError(f"Dataset path escapes split directory: {relative}")
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate

    @staticmethod
    def _channel_first(array: np.ndarray, channels: int, name: str, resolution: int) -> np.ndarray:
        if array.shape == (resolution, resolution, resolution, channels):
            array = np.moveaxis(array, -1, 0)
        if array.shape != (channels, resolution, resolution, resolution):
            raise ValueError(f"{name}: expected {(channels, resolution, resolution, resolution)}, got {array.shape}")
        return np.asarray(array, dtype=np.float32)

    @staticmethod
    def _scalar_channel(array: np.ndarray, name: str, resolution: int) -> np.ndarray:
        if array.ndim == 0 or array.size == 1:
            return np.full((1, resolution, resolution, resolution), float(array.reshape(-1)[0]), dtype=np.float32)
        if array.shape == (resolution, resolution, resolution):
            array = array[None, ...]
        elif array.shape == (resolution, resolution, resolution, 1):
            array = np.moveaxis(array, -1, 0)
        if array.shape != (1, resolution, resolution, resolution):
            raise ValueError(f"{name}: expected one scalar volume, got {array.shape}")
        return np.asarray(array, dtype=np.float32)

    def _load_target(self, path: Path) -> dict[str, torch.Tensor]:
        with np.load(path, allow_pickle=False) as data:
            resolution = int(np.asarray(data["resolution"]).reshape(-1)[0]) if "resolution" in data.files else int(data["occupancy"].shape[0])
            shape = (resolution, resolution, resolution)
            if "occupancy_coords" in data.files and self.sparse_targets:
                occupancy_coords = np.asarray(data["occupancy_coords"], dtype=np.int64).reshape(-1, 3)
                surface_coords = np.asarray(data.get("surface_coords", np.empty((0, 3))), dtype=np.int64).reshape(-1, 3)
                if (occupancy_coords.size and (occupancy_coords.min() < 0 or occupancy_coords.max() >= resolution)) or (surface_coords.size and (surface_coords.min() < 0 or surface_coords.max() >= resolution)):
                    raise ValueError(f"{path}: sparse coordinates are outside the {resolution}^3 grid")

                def sparse_values(key: str, channels: int, count: int) -> np.ndarray:
                    raw = np.asarray(data[key], dtype=np.float32) if key in data.files else np.empty((0, channels), dtype=np.float32)
                    if channels == 1 and raw.ndim == 1:
                        raw = raw[:, None]
                    if raw.size == 0:
                        raw = np.zeros((count, channels), dtype=np.float32)
                    if raw.shape != (count, channels):
                        raise ValueError(f"{path}: {key} must have shape {(count, channels)}, got {raw.shape}")
                    return raw

                def scalar_confidence(key: str, fallback: float) -> float:
                    return float(np.asarray(data[key]).reshape(-1)[0]) if key in data.files else fallback

                surface_count = len(surface_coords)
                material_conf = scalar_confidence("confidence_materials", 0.0)
                def sparse_confidence(sparse_key: str, scalar_key: str, fallback: float) -> torch.Tensor:
                    if sparse_key in data.files:
                        return torch.from_numpy(sparse_values(sparse_key, 1, surface_count).reshape(-1).clip(0.0, 1.0))
                    value = scalar_confidence(scalar_key, fallback)
                    return torch.full((surface_count,), value, dtype=torch.float32)

                sparse_tensors = {
                    "sparse_occupancy_coords": torch.from_numpy(occupancy_coords.copy()),
                    "sparse_surface_coords": torch.from_numpy(surface_coords.copy()),
                    "sparse_base_color_values": torch.from_numpy(sparse_values("base_color_values", 3, surface_count)),
                    "sparse_roughness_values": torch.from_numpy(sparse_values("roughness_values", 1, surface_count)),
                    "sparse_metallic_values": torch.from_numpy(sparse_values("metallic_values", 1, surface_count)),
                    "sparse_opacity_values": torch.from_numpy(sparse_values("opacity_values", 1, surface_count)),
                    "sparse_normal_values": torch.from_numpy(sparse_values("normal_values", 3, surface_count)),
                    "sparse_confidence_base_color": sparse_confidence("confidence_base_color_values", "confidence_base_color", material_conf),
                    "sparse_confidence_roughness": sparse_confidence("confidence_roughness_values", "confidence_roughness", material_conf),
                    "sparse_confidence_metallic": sparse_confidence("confidence_metallic_values", "confidence_metallic", material_conf),
                    "sparse_confidence_opacity": sparse_confidence("confidence_opacity_values", "confidence_opacity", material_conf),
                    "sparse_confidence_normals": torch.full((surface_count,), scalar_confidence("confidence_normals", 1.0), dtype=torch.float32),
                    "sparse_confidence_occupancy": torch.tensor(scalar_confidence("confidence_occupancy", 1.0), dtype=torch.float32),
                    "sparse_resolution": torch.tensor(resolution, dtype=torch.int32),
                }
                sparse_tensors["sample_weight"] = torch.tensor(float(np.asarray(data["sample_weight"]).reshape(-1)[0]) if "sample_weight" in data.files else 1.0)
                return sparse_tensors

            if "occupancy_coords" in data.files:
                occupancy = np.zeros(shape, dtype=np.float32)
                coords = np.asarray(data["occupancy_coords"], dtype=np.int64)
                if coords.size:
                    occupancy[coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0
                surface_coords = np.asarray(data.get("surface_coords", np.empty((0, 3))), dtype=np.int64)
                surface_mask = np.zeros(shape, dtype=np.float32)
                if surface_coords.size:
                    surface_mask[surface_coords[:, 0], surface_coords[:, 1], surface_coords[:, 2]] = 1.0
                attrs: dict[str, np.ndarray] = {}
                attr_specs = {
                    "base_color": (3, "base_color_values"),
                    "roughness": (1, "roughness_values"),
                    "metallic": (1, "metallic_values"),
                    "opacity": (1, "opacity_values"),
                    "normals": (3, "normal_values"),
                }
                for name, (channels, value_key) in attr_specs.items():
                    volume = np.zeros((channels, *shape), dtype=np.float32)
                    values = np.asarray(data[value_key], dtype=np.float32) if value_key in data.files else np.empty((0, channels), dtype=np.float32)
                    if values.ndim == 1 and channels == 1:
                        values = values[:, None]
                    if surface_coords.size and len(values):
                        volume[:, surface_coords[:, 0], surface_coords[:, 1], surface_coords[:, 2]] = values.T
                    attrs[name] = volume
                def scalar_confidence(key: str, fallback: float) -> float:
                    return float(np.asarray(data[key]).reshape(-1)[0]) if key in data.files else fallback
                occupancy_conf = scalar_confidence("confidence_occupancy", 1.0)
                material_conf = scalar_confidence("confidence_materials", 0.0)
                normal_conf = scalar_confidence("confidence_normals", 1.0)
                confidence_occupancy = np.full((1, *shape), occupancy_conf, dtype=np.float32)
                confidence_materials = np.zeros((1, *shape), dtype=np.float32)
                confidence_normals = np.zeros((1, *shape), dtype=np.float32)
                appearance_confidences = {
                    "confidence_base_color": "confidence_base_color_values",
                    "confidence_roughness": "confidence_roughness_values",
                    "confidence_metallic": "confidence_metallic_values",
                    "confidence_opacity": "confidence_opacity_values",
                }
                confidence_maps = {
                    "confidence_base_color": np.zeros((1, *shape), dtype=np.float32),
                    "confidence_roughness": np.zeros((1, *shape), dtype=np.float32),
                    "confidence_metallic": np.zeros((1, *shape), dtype=np.float32),
                    "confidence_opacity": np.zeros((1, *shape), dtype=np.float32),
                }
                if surface_coords.size:
                    xyz = (surface_coords[:, 0], surface_coords[:, 1], surface_coords[:, 2])
                    confidence_materials[0, *xyz] = material_conf
                    confidence_normals[0, *xyz] = normal_conf
                    for confidence_key, sparse_key in appearance_confidences.items():
                        if sparse_key in data.files:
                            values = np.asarray(data[sparse_key], dtype=np.float32).reshape(-1)
                            if len(values) != len(surface_coords):
                                raise ValueError(f"{path}: {sparse_key} must have one value per surface coordinate")
                        else:
                            # Backward compatibility with older sparse targets.
                            values = np.full((len(surface_coords),), scalar_confidence(confidence_key, material_conf), dtype=np.float32)
                        confidence_maps[confidence_key][0, *xyz] = np.clip(values, 0.0, 1.0)
                confidence_base_color = confidence_maps["confidence_base_color"]
                confidence_roughness = confidence_maps["confidence_roughness"]
                confidence_metallic = confidence_maps["confidence_metallic"]
                confidence_opacity = confidence_maps["confidence_opacity"]
            else:
                occupancy = np.asarray(data["occupancy"], dtype=np.float32)
                if occupancy.shape != shape:
                    raise ValueError(f"{path}: occupancy must be {resolution}^3, got {occupancy.shape}")
                if "surface_mask" in data.files:
                    surface_mask = self._scalar_channel(np.asarray(data["surface_mask"]), "surface_mask", resolution)[0]
                else:
                    # Backward compatibility: derive a binary boundary from occupancy.
                    from scipy.ndimage import binary_erosion
                    inside = occupancy > 0.5
                    surface_mask = (inside & ~binary_erosion(inside, structure=np.ones((3, 3, 3)), border_value=0)).astype(np.float32)
                attrs = {
                    "base_color": self._channel_first(data["base_color"], 3, "base_color", resolution),
                    "roughness": self._channel_first(data["roughness"], 1, "roughness", resolution),
                    "metallic": self._channel_first(data["metallic"], 1, "metallic", resolution),
                    "opacity": self._channel_first(data["opacity"], 1, "opacity", resolution),
                    "normals": self._channel_first(data["normals"], 3, "normals", resolution),
                }
                confidence_occupancy = self._scalar_channel(np.asarray(data["confidence_occupancy"]) if "confidence_occupancy" in data.files else np.asarray(1.0), "confidence_occupancy", resolution)
                confidence_materials = self._scalar_channel(np.asarray(data["confidence_materials"]) if "confidence_materials" in data.files else np.asarray(0.0), "confidence_materials", resolution)
                confidence_normals = self._scalar_channel(np.asarray(data["confidence_normals"]) if "confidence_normals" in data.files else np.asarray(1.0), "confidence_normals", resolution)
                confidence_base_color = self._scalar_channel(np.asarray(data["confidence_base_color"]) if "confidence_base_color" in data.files else confidence_materials, "confidence_base_color", resolution)
                confidence_roughness = self._scalar_channel(np.asarray(data["confidence_roughness"]) if "confidence_roughness" in data.files else confidence_materials, "confidence_roughness", resolution)
                confidence_metallic = self._scalar_channel(np.asarray(data["confidence_metallic"]) if "confidence_metallic" in data.files else confidence_materials, "confidence_metallic", resolution)
                confidence_opacity = self._scalar_channel(np.asarray(data["confidence_opacity"]) if "confidence_opacity" in data.files else confidence_materials, "confidence_opacity", resolution)

            result: dict[str, torch.Tensor] = {
                "occupancy": torch.from_numpy(occupancy[None]),
                "surface_mask": torch.from_numpy(np.asarray(surface_mask, dtype=np.float32)[None]),
                **{key: torch.from_numpy(value) for key, value in attrs.items()},
                "confidence_occupancy": torch.from_numpy(np.clip(confidence_occupancy, 0, 1)),
                "confidence_materials": torch.from_numpy(np.clip(confidence_materials, 0, 1)),
                "confidence_normals": torch.from_numpy(np.clip(confidence_normals, 0, 1)),
                "confidence_base_color": torch.from_numpy(np.clip(confidence_base_color, 0, 1)),
                "confidence_roughness": torch.from_numpy(np.clip(confidence_roughness, 0, 1)),
                "confidence_metallic": torch.from_numpy(np.clip(confidence_metallic, 0, 1)),
                "confidence_opacity": torch.from_numpy(np.clip(confidence_opacity, 0, 1)),
            }
            result["sample_weight"] = torch.tensor(float(np.asarray(data["sample_weight"]).reshape(-1)[0]) if "sample_weight" in data.files else 1.0)
        return result

    @staticmethod
    def _fit_rgba_to_square(source: Image.Image, augment: bool = False, size: int = 224) -> Image.Image:
        """Crop transparent margins, preserve aspect ratio, and alpha-composite.

        Transparent training examples receive varied backgrounds; evaluation
        uses a neutral grey background for deterministic preprocessing. Opaque
        photos retain their real background and are letterboxed, never stretched.
        """
        rgba = source.convert("RGBA")
        alpha = rgba.getchannel("A")
        has_transparency = alpha.getextrema()[0] < 255
        if has_transparency:
            bbox = alpha.point(lambda value: 255 if value > 8 else 0).getbbox()
            if bbox:
                rgba = rgba.crop(bbox)

        rgba.thumbnail((size - 32, size - 32), Image.Resampling.LANCZOS)
        if augment and has_transparency:
            # Keep backgrounds neutral-ish but varied to reduce the synthetic
            # render / transparent cutout domain gap without hiding the object.
            base = random.randint(55, 205)
            background_color = (base, min(225, max(35, base + random.randint(-28, 28))),
                                min(225, max(35, base + random.randint(-28, 28))))
        else:
            background_color = (127, 127, 127)
        canvas = Image.new("RGBA", (size, size), (*background_color, 255))
        x = (size - rgba.width) // 2
        y = (size - rgba.height) // 2
        canvas.alpha_composite(rgba, (x, y))
        return canvas.convert("RGB")

    def _load_image(self, path: Path) -> torch.Tensor:
        with Image.open(path) as source:
            image = self._fit_rgba_to_square(source, augment=self.augment)
        if self.augment:
            image = self._augment_image(image)
        array = np.asarray(image, dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float() / 255.0

    @staticmethod
    def _augment_image(image: Image.Image) -> Image.Image:
        # Photometric/domain augmentation only. We avoid horizontal flips and
        # arbitrary rotations because they would change the 3D canonical frame.
        if random.random() < 0.8:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
        if random.random() < 0.8:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.30))
        if random.random() < 0.7:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.65, 1.35))
        if random.random() < 0.35:
            # Camera white-balance / colour-temperature drift. Keep the range
            # modest so object identity and material colour remain learnable.
            array = np.asarray(image, dtype=np.float32).copy()
            gains = np.asarray([random.uniform(0.92, 1.08) for _ in range(3)], dtype=np.float32)
            gains /= max(float(gains.mean()), 1e-6)
            array = np.clip(array * gains[None, None, :], 0, 255).astype(np.uint8)
            image = Image.fromarray(array, mode="RGB")
        if random.random() < 0.20:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.15, 0.8)))
        if random.random() < 0.25:
            # Center-preserving zoom: random crop translation would move the
            # object relative to the canonical target and inject label noise.
            w, h = image.size
            scale = random.uniform(0.88, 1.18)
            inverse = 1.0 / scale
            image = image.transform(
                (w, h), Image.Transform.AFFINE,
                (inverse, 0.0, (w - w * inverse) * 0.5,
                 0.0, inverse, (h - h * inverse) * 0.5),
                resample=Image.Resampling.BICUBIC,
                fillcolor=(127, 127, 127),
            )
        if random.random() < 0.22:
            # Sensor noise is applied after geometric/photometric transforms.
            array = np.asarray(image, dtype=np.float32)
            sigma = random.uniform(0.5, 5.0)
            noise = np.random.normal(0.0, sigma, size=array.shape).astype(np.float32)
            image = Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8), mode="RGB")
        if random.random() < 0.18:
            import io
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=random.randint(55, 92))
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
        return image

    def _sample_view_count(self, available: int) -> int:
        """Training: 1..max_views views, favouring the single-photo use case."""
        upper = max(1, min(available, self.max_views))
        weights = [0.40, 0.25, 0.20, 0.15] + [0.05] * max(0, upper - 4)
        return random.choices(range(1, upper + 1), weights=weights[:upper], k=1)[0]

    @staticmethod
    def _evenly_spaced(group: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
        """Deterministic, well spread views for validation/evaluation."""
        if count >= len(group):
            return list(group)
        positions = np.linspace(0, len(group) - 1, count).round().astype(int)
        return [group[int(i)] for i in positions]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.groups:
            group = self.groups[index]
            canonical = group[0].get("target_frame") == "object_canonical"
            if canonical and self.augment:
                selected = random.sample(group, self._sample_view_count(len(group)))
            elif canonical:
                # No RNG outside training: validation/test numbers must be repeatable.
                selected = self._evenly_spaced(group, min(len(group), self.max_views))
            else:
                selected = group[: self.max_views]
            images = [self._load_image(self._safe_path(str(row["image"]))) for row in selected]
            angles = []
            angle_known = []
            for row in selected:
                explicit_known = row.get("camera_pose_known")
                if explicit_known is None or str(explicit_known).strip() == "":
                    # Backward compatibility: old manifests with numeric angles
                    # implicitly supplied a camera pose. New manifests should
                    # always set camera_pose_known explicitly.
                    azimuth_value = row.get("azimuth_degrees")
                    elevation_value = row.get("elevation_degrees")
                    known = (
                        azimuth_value is not None and elevation_value is not None
                        and str(azimuth_value).strip() != ""
                        and str(elevation_value).strip() != ""
                    )
                else:
                    known = str(explicit_known).strip().lower() in {"1", "true", "yes", "y"}
                if known:
                    angles.append([
                        np.deg2rad(float(row["azimuth_degrees"])),
                        np.deg2rad(float(row["elevation_degrees"])),
                    ])
                    angle_known.append(1.0)
                else:
                    # Zero is only a placeholder. camera_angle_mask prevents
                    # it being interpreted as a known frontal camera pose.
                    angles.append([0.0, 0.0])
                    angle_known.append(0.0)
            if self.augment and random.random() < self.camera_pose_dropout:
                angles = [[0.0, 0.0] for _ in angles]
                angle_known = [0.0 for _ in angle_known]
            # Do not duplicate/pad views here. The collator pads only when
            # another sample in the same batch has more views.
            mask = [1.0] * len(images)
            target = self._load_target(self._safe_path(str(group[0]["target"])))
            if "sample_weight" in group[0]:
                target["sample_weight"] = torch.tensor(float(group[0]["sample_weight"]))
            sample_id = str(
                group[0].get("object_id")
                or group[0].get("asset_id")
                or Path(str(group[0].get("target", f"object-{index}"))).stem
            )
            return {
                "image": torch.stack(images),
                "sample_id": sample_id,
                "camera_angles": torch.tensor(angles, dtype=torch.float32),
                "camera_angle_mask": torch.tensor(angle_known, dtype=torch.float32),
                "view_mask": torch.tensor(mask, dtype=torch.float32),
                **target,
            }

        path = self.legacy_files[index]
        with np.load(path, allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.uint8)
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"{path}: image must be HxWx3 RGB")
            image_pil = Image.fromarray(image, mode="RGB")
        if self.augment:
            image_pil = self._augment_image(image_pil)
        image_pil = image_pil.resize((224, 224), Image.Resampling.LANCZOS)
        image_tensor = torch.from_numpy(np.asarray(image_pil).copy()).permute(2, 0, 1).float() / 255.0
        target = self._load_target(path)
        return {
            "image": image_tensor.unsqueeze(0),
            "sample_id": path.stem,
            "camera_angles": torch.zeros((1, 2), dtype=torch.float32),
            "camera_angle_mask": torch.zeros((1,), dtype=torch.float32),
            "view_mask": torch.ones((1,), dtype=torch.float32),
            **target,
        }
