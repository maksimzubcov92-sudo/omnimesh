"""OMNIMESH Core v0.5: multi-view, DINOv2 and coarse-to-sparse 128^3.

This is architecture/training source, not a trained model. The recommended image backbone is official facebook/dinov2-small (Apache-2.0); a legacy timm DINOv2 variant is kept behind an explicit license-review gate due to conflicting checkpoint metadata.
The inference checkpoint stores the backbone weights inside the single Core state.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


# Pin the official checkpoint snapshot for reproducibility and license provenance.
DINOV2_HF_MODEL_ID = "facebook/dinov2-small"
DINOV2_HF_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def image_backbone_provenance(image_backbone: str, pretrained_backbone: bool = True) -> dict[str, str | bool | None]:
    """Return reproducible source/licence metadata for the image encoder."""
    if image_backbone == "dinov2_small_hf":
        return {
            "source": DINOV2_HF_MODEL_ID,
            "revision": DINOV2_HF_REVISION,
            "license": "Apache-2.0 (upstream model card and repository; recheck before redistribution)",
            "pretrained": bool(pretrained_backbone),
        }
    if image_backbone == "dinov2_vits14":
        return {
            "source": "timm/vit_small_patch14_dinov2.lvd142m",
            "revision": None,
            "license": "UNRESOLVED: conflicting model-card/config metadata; separate review required",
            "pretrained": bool(pretrained_backbone),
        }
    return {
        "source": "OMNIMESH-native",
        "revision": None,
        "license": "OMNIMESH project code; see project license",
        "pretrained": False,
    }


class ConvBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        groups = 8 if out_channels % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.GELU(),
        )
        self.skip = nn.Identity() if in_channels == out_channels and stride == 1 else nn.Conv2d(
            in_channels, out_channels, 1, stride=stride, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.skip(x)


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = 8 if out_channels % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.GELU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.block(x) + self.skip(x))


class Sparse128Refine3D(nn.Module):
    """Sparse local 64^3 -> 128^3 surface refinement.

    The coarse decoder predicts a dense 64^3 volume. This block upsamples that
    prediction as a base field, then evaluates a small coordinate-conditioned
    MLP only for active coarse cells near the predicted/ground-truth surface.
    Each active cell predicts its eight 2x2x2 child voxels (10 channels each).

    The final dense tensor is materialized for compatibility with the current
    loss, evaluation and marching-cubes code. High-resolution *learned compute*
    is sparse; this is not a sparse-convolution or O-Voxel implementation.
    """

    def __init__(self, in_channels: int = 32, hidden: int = 96, max_cells_per_sample: int = 32768):
        super().__init__()
        if max_cells_per_sample < 1:
            raise ValueError("max_cells_per_sample must be positive")
        self.max_cells_per_sample = int(max_cells_per_sample)
        self.cell_mlp = nn.Sequential(
            nn.Linear(in_channels + 4, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 8 * 10),
        )
        child_offsets = torch.tensor(
            [[z, y, x] for z in range(2) for y in range(2) for x in range(2)],
            dtype=torch.long,
        )
        self.register_buffer("child_offsets", child_offsets, persistent=False)

    @staticmethod
    def _predicted_surface_mask(coarse_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probability = torch.sigmoid(coarse_logits.detach().float())
        local_max = F.max_pool3d(probability, kernel_size=3, stride=1, padding=1)
        local_min = -F.max_pool3d(-probability, kernel_size=3, stride=1, padding=1)
        boundary_score = (local_max - local_min).clamp(0.0, 1.0)
        # Include uncertain coarse cells and cells with an actual local transition.
        mask = ((probability > 0.05) & (probability < 0.95)) | (boundary_score > 0.02)
        return mask[:, 0], boundary_score[:, 0]

    def forward(
        self,
        coarse_features: torch.Tensor,
        coarse_raw: torch.Tensor,
        refinement_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, depth, height, width = coarse_features.shape
        if (depth, height, width) != (64, 64, 64):
            raise ValueError("Sparse128Refine3D expects a 64^3 coarse feature volume")
        if coarse_raw.shape[:1] != (batch,) or coarse_raw.shape[1] != 10 or coarse_raw.shape[-3:] != (64, 64, 64):
            raise ValueError("coarse_raw must have shape [B,10,64,64,64]")

        base = F.interpolate(coarse_raw, scale_factor=2, mode="trilinear", align_corners=False)
        predicted_mask, boundary_score = self._predicted_surface_mask(coarse_raw[:, :1])
        if refinement_mask is not None:
            if refinement_mask.ndim == 5 and refinement_mask.shape[1] == 1:
                refinement_mask = refinement_mask[:, 0]
            if refinement_mask.shape[-3:] == (128, 128, 128):
                refinement_mask = F.max_pool3d(refinement_mask.float().unsqueeze(1), 2, 2)[:, 0]
            if refinement_mask.shape != predicted_mask.shape:
                raise ValueError("refinement_mask must have shape [B,64,64,64] or [B,1/64,128,128,128]")
            # Ground-truth surface cells are used as training candidates, while
            # predicted candidates remain present to limit train/inference drift.
            ground_truth_mask = refinement_mask > 0
            mask = predicted_mask | ground_truth_mask
        else:
            ground_truth_mask = None
            mask = predicted_mask

        base_flat = base.permute(0, 2, 3, 4, 1).reshape(-1, 10)
        refined_indices: list[torch.Tensor] = []
        refined_values: list[torch.Tensor] = []
        counts = []
        offsets = self.child_offsets
        high_resolution = 128
        coarse_axis = 63.0

        for batch_index in range(batch):
            coords = torch.nonzero(mask[batch_index], as_tuple=False)  # z,y,x
            if coords.numel() == 0:
                counts.append(0)
                continue
            scores = boundary_score[batch_index, coords[:, 0], coords[:, 1], coords[:, 2]]
            if ground_truth_mask is not None:
                # During early training coarse predictions may be nearly uniform.
                # Prioritize known surface cells so the sparse head still receives
                # useful positive supervision before the coarse head has converged.
                gt_flags = ground_truth_mask[batch_index, coords[:, 0], coords[:, 1], coords[:, 2]]
                scores = scores + gt_flags.to(scores.dtype) * 2.0
            if coords.shape[0] > self.max_cells_per_sample:
                selected = torch.topk(scores, k=self.max_cells_per_sample, sorted=False).indices
                coords = coords[selected]
            counts.append(int(coords.shape[0]))

            z, y, x = coords.unbind(dim=1)
            local_features = coarse_features[batch_index, :, z, y, x].transpose(0, 1)
            coarse_occ = coarse_raw[batch_index, 0, z, y, x].unsqueeze(1)
            xyz = torch.stack((x, y, z), dim=1).to(dtype=local_features.dtype)
            xyz = (xyz / coarse_axis) * 2.0 - 1.0
            mlp_input = torch.cat((local_features, xyz, coarse_occ.to(local_features.dtype)), dim=1)
            children = self.cell_mlp(mlp_input).reshape(-1, 8, 10)

            child_coords = coords[:, None, :] * 2 + offsets[None, :, :]
            child_z = child_coords[..., 0]
            child_y = child_coords[..., 1]
            child_x = child_coords[..., 2]
            flat_indices = (
                batch_index * (high_resolution ** 3)
                + child_z * (high_resolution ** 2)
                + child_y * high_resolution
                + child_x
            ).reshape(-1)
            refined_indices.append(flat_indices)
            refined_values.append(children.reshape(-1, 10))

        if refined_indices:
            indices = torch.cat(refined_indices, dim=0).long()
            values = torch.cat(refined_values, dim=0).to(dtype=base_flat.dtype)
            high_flat = base_flat.index_copy(0, indices, values)
        else:
            high_flat = base_flat
        high_raw = high_flat.reshape(batch, high_resolution, high_resolution, high_resolution, 10).permute(0, 4, 1, 2, 3).contiguous()
        return high_raw, torch.tensor(counts, dtype=torch.int32, device=coarse_features.device)


class Dense128Refine3D(nn.Module):
    """Legacy dense 64->128 refinement kept only for old checkpoint loading."""

    def __init__(self, in_channels: int = 32, hidden: int = 8):
        super().__init__()
        groups = 4 if hidden % 4 == 0 else 1
        self.reduce = nn.Sequential(
            nn.Conv3d(in_channels, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(groups, hidden), nn.GELU(),
        )
        self.depthwise = nn.Conv3d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.pointwise = nn.Sequential(
            nn.Conv3d(hidden, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(groups, hidden), nn.GELU(),
        )
        self.output = nn.Conv3d(hidden, 10, kernel_size=1)

    def forward(self, coarse: torch.Tensor) -> torch.Tensor:
        high = F.interpolate(coarse, scale_factor=2, mode="trilinear", align_corners=False)
        x = self.reduce(high)
        x = x + self.pointwise(self.depthwise(x))
        return self.output(x)


class OmniMeshCore(nn.Module):
    """One image-conditioned student network.

    Inputs:
      - single view [B,3,224,224], or
      - multi-view [B,V,3,224,224], with optional camera_angles [B,V,2]
        (azimuth/elevation in radians) and view_mask [B,V].

    Outputs are occupancy, base colour, roughness, metallic, opacity, normals.
    voxel_resolution supports 64 (legacy) and 128 (coarse-to-fine).
    """

    def __init__(
        self,
        image_size: int = 224,
        latent_dim: int = 256,
        image_layers: int = 6,
        image_heads: int = 8,
        voxel_resolution: int = 64,
        image_backbone: str = "native",
        pretrained_backbone: bool = False,
        freeze_backbone: bool = True,
        sparse_refine_max_cells: int = 32768,
        decoder_type: str | None = None,
    ):
        super().__init__()
        if image_size != 224:
            raise ValueError("The current student architecture expects 224x224 input images.")
        if voxel_resolution not in (64, 128):
            raise ValueError("voxel_resolution must be 64 or 128")
        if latent_dim % image_heads:
            raise ValueError("latent_dim must be divisible by image_heads.")
        allowed_backbones = {"native", "dinov2_small_hf", "dinov2_vits14"}
        if image_backbone not in allowed_backbones:
            raise ValueError(f"image_backbone must be one of {sorted(allowed_backbones)}")
        # A missing decoder_type identifies a checkpoint created before v0.5.
        # Preserve its dense 128 decoder for inference/weight-resume compatibility.
        expected_decoder = (
            ("dense128_legacy" if decoder_type is None else decoder_type)
            if voxel_resolution == 128 else "dense64_v1"
        )
        allowed_decoders = {64: {"dense64_v1"}, 128: {"dense128_legacy", "sparse_surface128_v1"}}
        if expected_decoder not in allowed_decoders[voxel_resolution]:
            raise ValueError(f"decoder_type {expected_decoder!r} is incompatible with voxel_resolution={voxel_resolution}")
        if sparse_refine_max_cells < 1:
            raise ValueError("sparse_refine_max_cells must be positive")

        self.config = {
            "image_size": image_size,
            "latent_dim": latent_dim,
            "image_layers": image_layers,
            "image_heads": image_heads,
            "voxel_resolution": voxel_resolution,
            "image_backbone": image_backbone,
            # The full image-backbone state is stored in this checkpoint. Recreate
            # architecture without downloading pretrained weights at inference.
            "pretrained_backbone": False,
            "freeze_backbone": freeze_backbone,
            "decoder_type": expected_decoder,
            "sparse_refine_max_cells": int(sparse_refine_max_cells),
        }
        self.image_backbone_name = image_backbone
        if image_backbone == "native":
            self.image_stem = nn.Sequential(
                ConvBlock2D(3, 64, stride=2),
                ConvBlock2D(64, 128, stride=2),
                ConvBlock2D(128, latent_dim, stride=2),
            )
            self.image_position = nn.Parameter(torch.zeros(1, 28 * 28, latent_dim))
            token_dim = latent_dim
            self.dinov2 = None
            self.image_projection = nn.Identity()
            nn.init.trunc_normal_(self.image_position, std=0.02)
        elif image_backbone == "dinov2_small_hf":
            # Official facebook/dinov2-small checkpoint. The HF model page and
            # upstream DINOv2 repo declare Apache-2.0 for this model/code. The
            # pretrained state is copied into OMNIMESH's single student checkpoint
            # after training; inference reconstructs the architecture offline.
            try:
                from transformers import Dinov2Config, Dinov2Model
            except ImportError as exc:
                raise RuntimeError(
                    "The facebook/dinov2-small backbone requires transformers. "
                    "Install training/requirements.txt before training/inference."
                ) from exc
            dino_config = Dinov2Config(
                image_size=518,
                patch_size=14,
                num_channels=3,
                hidden_size=384,
                num_hidden_layers=12,
                num_attention_heads=6,
                mlp_ratio=4,
                qkv_bias=True,
                layerscale_value=1.0,
                layer_norm_eps=1e-6,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
                use_swiglu_ffn=False,
            )
            if pretrained_backbone:
                self.dinov2 = Dinov2Model.from_pretrained(
                    DINOV2_HF_MODEL_ID, revision=DINOV2_HF_REVISION,
                    config=dino_config, use_safetensors=True
                )
            else:
                self.dinov2 = Dinov2Model(dino_config)
            token_dim = 384
            self.image_stem = None
            self.register_parameter("image_position", None)
            self.image_projection = nn.Linear(token_dim, latent_dim)
            self.register_buffer("dino_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
            self.register_buffer("dino_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))
            if freeze_backbone:
                for parameter in self.dinov2.parameters():
                    parameter.requires_grad_(False)
        else:
            # Legacy timm checkpoint retained for loading old experiments only.
            # Its checkpoint metadata conflicts (Apache badge vs CC-BY-NC config);
            # do not use for commercial training without separate clearance.
            try:
                import timm
            except ImportError as exc:
                raise RuntimeError("Legacy DINOv2 timm backbone requires timm. Install training/requirements.txt.") from exc
            self.dinov2 = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=bool(pretrained_backbone),
                num_classes=0,
                img_size=image_size,
                dynamic_img_size=True,
            )
            token_dim = 384
            self.image_stem = None
            self.register_parameter("image_position", None)
            self.image_projection = nn.Linear(token_dim, latent_dim)
            self.register_buffer("dino_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
            self.register_buffer("dino_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))
            if freeze_backbone:
                for parameter in self.dinov2.parameters():
                    parameter.requires_grad_(False)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=image_heads, dim_feedforward=latent_dim * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.image_encoder = nn.TransformerEncoder(encoder_layer, num_layers=image_layers)
        self.image_norm = nn.LayerNorm(latent_dim)
        self.camera_projection = nn.Sequential(nn.Linear(4, latent_dim), nn.Tanh())

        self.latent_queries = nn.Parameter(torch.randn(1, 64, latent_dim) * 0.02)
        self.cross_attention = nn.MultiheadAttention(latent_dim, image_heads, batch_first=True, dropout=0.0)
        self.query_norm = nn.LayerNorm(latent_dim)
        self.query_ffn = nn.Sequential(nn.Linear(latent_dim, latent_dim * 4), nn.GELU(), nn.Linear(latent_dim * 4, latent_dim))
        self.query_ffn_norm = nn.LayerNorm(latent_dim)

        self.decoder_stages = nn.ModuleList([
            ConvBlock3D(latent_dim, 192), ConvBlock3D(192, 128),
            ConvBlock3D(128, 64), ConvBlock3D(64, 32),
        ])
        if expected_decoder == "dense128_legacy":
            self.output_head = None
            self.refine_128 = Dense128Refine3D(32, 8)
        else:
            self.output_head = nn.Sequential(nn.Conv3d(32, 32, 3, padding=1), nn.GELU(), nn.Conv3d(32, 10, 1))
            self.refine_128 = (
                Sparse128Refine3D(32, hidden=96, max_cells_per_sample=sparse_refine_max_cells)
                if expected_decoder == "sparse_surface128_v1" else None
            )

    @staticmethod
    def _camera_features(camera_angles: torch.Tensor) -> torch.Tensor:
        azimuth = camera_angles[..., 0]
        elevation = camera_angles[..., 1]
        return torch.stack((torch.sin(azimuth), torch.cos(azimuth), torch.sin(elevation), torch.cos(elevation)), dim=-1)

    def _encode_views(self, images: torch.Tensor) -> torch.Tensor:
        batch, views = images.shape[:2]
        flat = images.reshape(batch * views, 3, 224, 224)
        if self.image_backbone_name == "native":
            features = self.image_stem(flat)
            tokens = features.flatten(2).transpose(1, 2)
            tokens = tokens + self.image_position
        else:
            dino_input = (images - self.dino_mean) / self.dino_std
            dino_input = dino_input.reshape(batch * views, 3, 224, 224)
            if self.image_backbone_name == "dinov2_small_hf":
                dino_output = self.dinov2(pixel_values=dino_input)
                tokens = getattr(dino_output, "last_hidden_state", None)
                if tokens is None and isinstance(dino_output, (tuple, list)):
                    tokens = dino_output[0]
            else:
                dino_output = self.dinov2.forward_features(dino_input)
                if isinstance(dino_output, dict):
                    tokens = dino_output.get("x_norm_patchtokens")
                    if tokens is None:
                        tokens = dino_output.get("x", dino_output.get("last_hidden_state"))
                else:
                    tokens = dino_output
            if tokens is None or tokens.ndim != 3:
                raise RuntimeError("DINOv2 backbone must return [batch, tokens, channels]")
            # Hugging Face returns CLS + patch tokens; timm variants may expose
            # either only patches or the full sequence. Use CLS only for visual
            # retrieval; the student receives spatial patch tokens.
            if tokens.shape[1] == 257:
                tokens = tokens[:, 1:, :]
            tokens = self.image_projection(tokens)
        return tokens.reshape(batch, views, tokens.shape[1], tokens.shape[2])

    def forward(
        self,
        image: torch.Tensor,
        camera_angles: torch.Tensor | None = None,
        view_mask: torch.Tensor | None = None,
        camera_angle_mask: torch.Tensor | None = None,
        refinement_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if image.ndim == 4:
            image = image.unsqueeze(1)
        if image.ndim != 5 or image.shape[2:] != (3, 224, 224):
            raise ValueError("Expected image tensor [B,V,3,224,224] or [B,3,224,224].")
        batch, views = image.shape[:2]
        camera_angles_were_supplied = camera_angles is not None
        if camera_angles is None:
            camera_angles = torch.zeros((batch, views, 2), dtype=image.dtype, device=image.device)
        elif camera_angles.ndim == 2:
            camera_angles = camera_angles.unsqueeze(0).expand(batch, -1, -1)
        if camera_angles.shape != (batch, views, 2):
            raise ValueError(f"camera_angles must have shape {(batch, views, 2)}")
        if view_mask is None:
            view_mask = torch.ones((batch, views), dtype=image.dtype, device=image.device)
        if view_mask.shape != (batch, views):
            raise ValueError(f"view_mask must have shape {(batch, views)}")
        if camera_angle_mask is None:
            # Backward-compatible callers that explicitly supply camera angles
            # are assumed to know them. No-angle callers get a zero mask.
            camera_angle_mask = torch.ones((batch, views), dtype=image.dtype, device=image.device) if camera_angles_were_supplied else torch.zeros((batch, views), dtype=image.dtype, device=image.device)
        elif camera_angle_mask.ndim == 1:
            camera_angle_mask = camera_angle_mask.unsqueeze(0).expand(batch, -1)
        if camera_angle_mask.shape != (batch, views):
            raise ValueError(f"camera_angle_mask must have shape {(batch, views)}")

        tokens = self._encode_views(image)
        camera_tokens = self.camera_projection(self._camera_features(camera_angles)).unsqueeze(2)
        camera_tokens = camera_tokens * camera_angle_mask.to(dtype=tokens.dtype).clamp(0, 1).view(batch, views, 1, 1)
        tokens = tokens + camera_tokens
        # Every view is encoded independently and the 3D queries attend over the
        # concatenation of all valid views' tokens. (Averaging token i of view A
        # with token i of view B mixes unrelated image locations and destroys
        # the geometry cue that multiple viewpoints are meant to provide.)
        # Padded views are excluded through key_padding_mask, so the output does
        # not depend on how many padding views a batch contains.
        token_count = tokens.shape[2]
        flat_tokens = self.image_encoder(tokens.reshape(batch * views, token_count, -1))
        flat_tokens = self.image_norm(flat_tokens)
        tokens = flat_tokens.reshape(batch, views * token_count, -1)
        view_valid = view_mask.to(dtype=torch.float32) >= 0.5
        # A sample with no valid view would give NaN attention; always keep view 0.
        view_valid = view_valid.clone()
        view_valid[:, 0] = True
        key_padding_mask = (~view_valid).unsqueeze(2).expand(batch, views, token_count).reshape(batch, views * token_count)

        queries = self.latent_queries.expand(batch, -1, -1)
        attended, _ = self.cross_attention(
            queries, tokens, tokens, key_padding_mask=key_padding_mask, need_weights=False
        )
        latent = self.query_norm(queries + attended)
        latent = self.query_ffn_norm(latent + self.query_ffn(latent))
        volume = latent.transpose(1, 2).reshape(batch, -1, 4, 4, 4)
        use_channels_last_3d = bool(
            image.is_cuda
            and self.decoder_stages[0].block[0].weight.is_contiguous(memory_format=torch.channels_last_3d)
        )
        if use_channels_last_3d:
            volume = volume.contiguous(memory_format=torch.channels_last_3d)

        for stage, resolution in zip(self.decoder_stages, (8, 16, 32, 64)):
            volume = F.interpolate(volume, size=(resolution, resolution, resolution), mode="trilinear", align_corners=False)
            if use_channels_last_3d:
                volume = volume.contiguous(memory_format=torch.channels_last_3d)
            volume = stage(volume)

        coarse_raw = None if self.output_head is None else self.output_head(volume)
        sparse_refined_cells = None
        if self.config["decoder_type"] == "dense128_legacy":
            raw = self.refine_128(volume)
        elif self.refine_128 is not None:
            raw, sparse_refined_cells = self.refine_128(volume, coarse_raw, refinement_mask=refinement_mask)
        else:
            raw = coarse_raw
        normals = F.normalize(raw[:, 7:10], dim=1, eps=1e-6)
        result = {
            "occupancy_logits": raw[:, 0:1],
            "base_color": torch.sigmoid(raw[:, 1:4]),
            "roughness": torch.sigmoid(raw[:, 4:5]),
            "metallic": torch.sigmoid(raw[:, 5:6]),
            "opacity": torch.sigmoid(raw[:, 6:7]),
            "normals": normals,
        }
        if self.config["decoder_type"] == "sparse_surface128_v1":
            result["coarse_occupancy_logits"] = coarse_raw[:, 0:1]
            result["sparse_refined_cells"] = sparse_refined_cells
        return result
