from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from skimage.measure import marching_cubes

from model import OmniMeshCore
from postprocess_mesh import postprocess_output_mesh


def _decode_background_removal_result(result: object) -> Image.Image:
    """Normalize rembg's supported PIL/bytes/array return variants."""
    import io

    if isinstance(result, Image.Image):
        return result.convert("RGBA")
    if isinstance(result, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(result))) as decoded:
            return decoded.convert("RGBA")
    if isinstance(result, np.ndarray):
        array = np.asarray(result)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGBA")
    raise TypeError(f"Unsupported rembg output type: {type(result).__name__}")


def configure_inference(device: torch.device) -> torch.dtype | None:
    """Enable fast, numerically safe CUDA paths once per inference process.

    Returns the autocast dtype (BF16 on Ampere+, FP16 otherwise) or ``None``.
    Set ``OMNIMESH_INFER_AMP=0`` to force full FP32 for debugging.
    """
    if device.type != "cuda":
        return None
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    mode = os.environ.get("OMNIMESH_INFER_AMP", "auto").strip().lower()
    if mode in {"0", "false", "no", "off", "fp32"}:
        return None
    if mode in {"fp16", "float16", "half"}:
        return torch.float16
    if mode in {"bf16", "bfloat16"}:
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def convert_conv3d_weights_to_channels_last(model: torch.nn.Module) -> None:
    """Same layout training uses; only 5D Conv3d weights support channels_last_3d."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.weight.data = module.weight.data.contiguous(memory_format=torch.channels_last_3d)


def load_input(path: Path, device: torch.device) -> tuple[torch.Tensor, dict[str, object]]:
    with Image.open(path) as source:
        image = source.convert("RGBA")

    # Optional background removal is deliberately opt-in. Transparent images
    # are cropped using alpha without requiring a remote service.
    # Try local background removal when rembg is installed. It falls back
    # gracefully to alpha-crop/letterbox when the optional dependency is absent.
    background_mode = os.environ.get("OMNIMESH_REMOVE_BACKGROUND", "auto").strip().lower()
    background_status: dict[str, object] = {"mode": background_mode, "removed": False, "status": "not_requested"}
    if background_mode in {"1", "true", "yes", "auto"}:
        try:
            from rembg import remove  # optional local model; first use may download weights to local cache
            image = _decode_background_removal_result(remove(image))
            background_status.update({"removed": True, "status": "removed_locally"})
        except ImportError:
            background_status.update({"status": "rembg_not_installed", "fallback": "alpha_crop_and_letterbox"})
            if background_mode in {"1", "true", "yes"}:
                raise RuntimeError("OMNIMESH_REMOVE_BACKGROUND is enabled but optional package rembg is not installed")
        except Exception as exc:
            background_status.update({"status": "rembg_failed", "error": f"{type(exc).__name__}: {exc}", "fallback": "alpha_crop_and_letterbox"})
            if background_mode in {"1", "true", "yes"}:
                raise RuntimeError(f"Background removal failed: {type(exc).__name__}: {exc}") from exc
    elif background_mode not in {"0", "false", "no", "off"}:
        raise ValueError("OMNIMESH_REMOVE_BACKGROUND must be auto, 0, or 1")

    alpha = image.getchannel("A")
    alpha_extrema = alpha.getextrema()
    if alpha_extrema and alpha_extrema[0] < 250:
        bbox = alpha.point(lambda value: 255 if value > 8 else 0).getbbox()
        if bbox:
            image = image.crop(bbox)

    # Preserve aspect ratio: stretch-resizing a portrait photo into a square
    # distorts geometry and makes the camera projection inconsistent.
    image.thumbnail((192, 192), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (224, 224), (126, 126, 126, 255))
    x = (224 - image.width) // 2
    y = (224 - image.height) // 2
    canvas.alpha_composite(image, (x, y))
    image = canvas.convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).to(device), background_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one trained OMNIMESH Core checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="One image or 2-4 ordered views of the same object")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--azimuths", type=float, nargs="*", default=None, help="Optional per-view camera azimuths in degrees")
    parser.add_argument("--elevations", type=float, nargs="*", default=None, help="Optional per-view camera elevations in degrees")
    args = parser.parse_args()
    if len(args.input) > 4:
        parser.error("At most four views are supported")
    if not 0.0 < args.threshold < 1.0:
        parser.error("threshold must be between 0 and 1")
    if (args.azimuths is None) != (args.elevations is None):
        parser.error("Provide both --azimuths and --elevations, or neither when camera poses are unknown")
    if args.azimuths is not None and len(args.azimuths) != len(args.input):
        parser.error("azimuths count must match input image count")
    if args.elevations is not None and len(args.elevations) != len(args.input):
        parser.error("elevations count must match input image count")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location=device)
    if checkpoint.get("format") != "omnim-core-student-v1":
        raise ValueError("Unsupported checkpoint format. Expected omnim-core-student-v1.")

    model = OmniMeshCore(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    amp_dtype = configure_inference(device)
    channels_last_3d = False
    if device.type == "cuda":
        convert_conv3d_weights_to_channels_last(model)
        channels_last_3d = True
    loaded_inputs = [load_input(path, device) for path in args.input]
    image = torch.stack([item[0] for item in loaded_inputs]).unsqueeze(0)
    preprocessing_reports = [item[1] for item in loaded_inputs]
    camera_pose_values_supplied = args.azimuths is not None and args.elevations is not None
    if camera_pose_values_supplied:
        azimuths = list(args.azimuths)
        elevations = list(args.elevations)
    else:
        # Do not invent a frontal/regular turntable camera for arbitrary photos.
        azimuths = [float("nan")] * len(args.input)
        elevations = [float("nan")] * len(args.input)
    known_mask = []
    angle_values = []
    for azimuth, elevation in zip(azimuths, elevations):
        az_known = np.isfinite(azimuth)
        el_known = np.isfinite(elevation)
        if az_known != el_known:
            parser.error("Each camera angle must provide both finite azimuth/elevation or both 'nan' for unknown")
        known = bool(az_known and el_known)
        known_mask.append(1.0 if known else 0.0)
        angle_values.append([np.deg2rad(azimuth), np.deg2rad(elevation)] if known else [0.0, 0.0])
    camera_pose_known = all(value > 0.5 for value in known_mask)
    camera_angles = torch.tensor([angle_values], dtype=torch.float32, device=device)
    camera_angle_mask = torch.tensor([known_mask], dtype=torch.float32, device=device)
    view_mask = torch.ones((1, len(args.input)), dtype=torch.float32, device=device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=amp_dtype or torch.float32,
        enabled=amp_dtype is not None,
    ):
        output = model(image, camera_angles=camera_angles, view_mask=view_mask, camera_angle_mask=camera_angle_mask)

    resolution = int(checkpoint.get("model_config", {}).get("voxel_resolution", output["occupancy_logits"].shape[-1]))
    probabilities = torch.sigmoid(output["occupancy_logits"])[0, 0].float().cpu().numpy()
    occupied_fraction = float((probabilities >= args.threshold).mean())
    probability_max = float(probabilities.max())
    if probability_max < args.threshold or occupied_fraction <= 0.00001:
        raise RuntimeError("The checkpoint produced no meaningful occupied 3D volume. The model may be undertrained.")
    boundary_band = probabilities[(probabilities > 0.05) & (probabilities < 0.95)]
    uncertainty_proxy = float(1.0 - (np.abs(boundary_band - 0.5) * 2.0).mean()) if boundary_band.size else 1.0

    # Pad with empty space so an object touching the grid border still yields a
    # closed surface, then undo the padding offset.
    vertices_zyx, faces, _, _ = marching_cubes(np.pad(probabilities, 1, mode="constant", constant_values=0.0), level=args.threshold)
    vertices_zyx = vertices_zyx - 1.0
    # Voxel i has its centre at -1 + (i + 0.5) * 2 / resolution. This is the same
    # convention used by build_npz_dataset.py (targets) and evaluate.py (metrics);
    # the previous (resolution - 1) mapping scaled meshes by ~1.6% at 64^3.
    vertices_xyz = vertices_zyx[:, ::-1]
    vertices_xyz = ((vertices_xyz + 0.5) / resolution) * 2.0 - 1.0
    colors = output["base_color"][0].float().cpu().numpy()
    opacity = output["opacity"][0, 0].float().cpu().numpy()
    roughness = output["roughness"][0, 0].float().cpu().numpy()
    metallic = output["metallic"][0, 0].float().cpu().numpy()
    normals = output["normals"][0].float().cpu().numpy()
    zyx = np.clip(np.rint(vertices_zyx).astype(np.int32), 0, resolution - 1)
    z, y, x = zyx[:, 0], zyx[:, 1], zyx[:, 2]
    vertex_rgb = np.clip(colors[:, z, y, x].T * 255.0, 0, 255).astype(np.uint8)
    vertex_alpha = np.clip(opacity[z, y, x] * 255.0, 0, 255).astype(np.uint8)
    vertex_rgba = np.column_stack([vertex_rgb, vertex_alpha])
    vertex_normals = normals[:, z, y, x].T

    mesh = trimesh.Trimesh(vertices=vertices_xyz, faces=faces, vertex_normals=vertex_normals, vertex_colors=vertex_rgba, process=True)
    vertex_roughness = roughness[z, y, x]
    vertex_metallic = metallic[z, y, x]
    mesh, cleanup = postprocess_output_mesh(mesh, vertex_roughness, vertex_metallic)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output, file_type="glb")
    material_report = {
        "resolution": resolution,
        "decoder_type": checkpoint.get("model_config", {}).get("decoder_type", "dense64_v1"),
        "sparse_refined_cells": (
            [int(value) for value in output["sparse_refined_cells"].detach().cpu().tolist()]
            if output.get("sparse_refined_cells") is not None else None
        ),
        "sparse_refine_max_cells": checkpoint.get("model_config", {}).get("sparse_refine_max_cells"),
        "input_views": [str(path) for path in args.input],
        "camera_azimuths_degrees": azimuths,
        "camera_elevations_degrees": elevations,
        "camera_pose_known": camera_pose_known,
        "camera_pose_known_per_view": [bool(value) for value in known_mask],
        "input_preprocessing": preprocessing_reports,
        "occupied_fraction": occupied_fraction,
        "max_occupancy_probability": probability_max,
        "uncertainty_proxy_uncalibrated": uncertainty_proxy,
        "uncertainty_note": "Heuristic entropy-like proxy; not calibrated confidence and not a production approval metric.",
        "base_color_mean": [float(v) for v in colors.mean(axis=(1, 2, 3))],
        "roughness_mean": float(roughness.mean()),
        "metallic_mean": float(metallic.mean()),
        "postprocess": cleanup,
        "trained_epoch": int(checkpoint.get("epoch", 0)),
        "production_approved": bool(checkpoint.get("production_approved", False)),
        "inference_acceleration": {
            "device": str(device),
            "tf32": device.type == "cuda",
            "cudnn_benchmark": device.type == "cuda",
            "channels_last_3d": channels_last_3d,
            "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_dtype else None,
        },
    }
    args.output.with_suffix(".materials.json").write_text(json.dumps(material_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.output} ({len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces) on {device}")


if __name__ == "__main__":
    main()
