"""Batch-predict GLBs for an evaluation split and write camera-aligned CSV."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from dataset import CanonicalVoxelDataset
from model import OmniMeshCore
from postprocess_mesh import postprocess_output_mesh


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one GLB per object in a CanonicalVoxelDataset split")
    parser.add_argument("--data", type=Path, required=True, help="test split directory (must contain manifest.jsonl)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-objects", type=int, default=0, help="0 means all objects")
    parser.add_argument("--max-views", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.max_objects < 0 or not 1 <= args.max_views <= 8:
        parser.error("threshold must be (0,1), max-objects >= 0, max-views 1..8")
    if not (args.data / "manifest.jsonl").is_file():
        raise FileNotFoundError("Expected manifest.jsonl in the evaluation split directory")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("format") != "omnim-core-student-v1" or not checkpoint.get("trained"):
        raise ValueError("Checkpoint is not a trained OMNIMESH Core artifact")
    model = OmniMeshCore(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    dataset = CanonicalVoxelDataset(args.data, augment=False, max_views=args.max_views)
    if not dataset.groups:
        raise ValueError("Batch predictions require object-grouped manifest rows")

    output_dir = args.output.resolve()
    mesh_dir = output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    total = min(len(dataset), args.max_objects) if args.max_objects else len(dataset)
    autocast_enabled = device.type == "cuda"
    autocast_dtype = torch.bfloat16 if autocast_enabled and torch.cuda.is_bf16_supported() else torch.float16

    for index in range(total):
        group = dataset.groups[index]
        object_id = str(group[0].get("object_id", f"object-{index:06d}"))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", object_id):
            errors.append({"object_id": object_id, "reason": "invalid object_id"})
            continue
        try:
            sample = dataset[index]
            image = sample["image"].unsqueeze(0).to(device)
            angles = sample["camera_angles"].unsqueeze(0).to(device)
            view_mask = sample["view_mask"].unsqueeze(0).to(device)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                prediction = model(image, camera_angles=angles, view_mask=view_mask)
            resolution = int(checkpoint.get("model_config", {}).get("voxel_resolution", prediction["occupancy_logits"].shape[-1]))
            probability = torch.sigmoid(prediction["occupancy_logits"])[0, 0].float().cpu().numpy()
            occupied_fraction = float((probability >= args.threshold).mean())
            if float(probability.max()) < args.threshold or occupied_fraction <= 1e-6:
                raise RuntimeError("network returned an empty volume")
            vertices_zyx, faces, _, _ = marching_cubes(probability, level=args.threshold)
            vertices_xyz = (vertices_zyx[:, ::-1] / max(1, resolution - 1) - 0.5) * 2.0
            colors = prediction["base_color"][0].float().cpu().numpy()
            opacity = prediction["opacity"][0, 0].float().cpu().numpy()
            roughness = prediction["roughness"][0, 0].float().cpu().numpy()
            metallic = prediction["metallic"][0, 0].float().cpu().numpy()
            normals = prediction["normals"][0].float().cpu().numpy()
            zyx = np.clip(np.rint(vertices_zyx).astype(np.int32), 0, resolution - 1)
            z, y, x = zyx[:, 0], zyx[:, 1], zyx[:, 2]
            rgba = np.column_stack([
                np.clip(colors[:, z, y, x].T * 255.0, 0, 255).astype(np.uint8),
                np.clip(opacity[z, y, x] * 255.0, 0, 255).astype(np.uint8),
            ])
            vertex_normals = normals[:, z, y, x].T
            mesh = trimesh.Trimesh(vertices=vertices_xyz, faces=faces, vertex_normals=vertex_normals, vertex_colors=rgba, process=True)
            mesh, cleanup = postprocess_output_mesh(mesh, roughness[z, y, x], metallic[z, y, x])
            mesh_path = mesh_dir / f"{object_id}.glb"
            mesh.export(mesh_path, file_type="glb")
            first = group[0]
            reference_image = dataset._safe_path(str(first["image"]))
            rows.append({
                "object_id": object_id,
                "reference_image": str(reference_image),
                "mesh_path": str(mesh_path),
                "azimuth_degrees": float(first.get("azimuth_degrees", 0.0)),
                "elevation_degrees": float(first.get("elevation_degrees", 0.0)),
                "input_views": int(sample["view_mask"].sum().item()),
                "occupied_fraction": occupied_fraction,
                "uncertainty_proxy_uncalibrated": float(1.0 - 2.0 * np.abs(probability - 0.5).mean()),
                "watertight": bool(mesh.is_watertight),
                "faces": int(len(mesh.faces)),
            })
            print(f"[{index + 1}/{total}] {object_id} -> {mesh_path.name}", flush=True)
        except Exception as exc:
            errors.append({"object_id": object_id, "reason": f"{type(exc).__name__}: {exc}"})

    manifest_path = output_dir / "predictions.csv"
    fields = ["object_id", "reference_image", "mesh_path", "azimuth_degrees", "elevation_degrees", "input_views", "occupied_fraction", "uncertainty_proxy_uncalibrated", "watertight", "faces"]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (output_dir / "prediction_failures.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"predicted_objects": len(rows), "failed_objects": len(errors), "manifest": str(manifest_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
