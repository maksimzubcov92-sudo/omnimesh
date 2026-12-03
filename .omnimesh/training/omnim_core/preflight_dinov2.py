from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch

from model import DINOV2_HF_MODEL_ID, DINOV2_HF_REVISION, OmniMeshCore


def state_dict_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        value = tensor.detach().contiguous().cpu()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pinned official DINOv2-small weights and validate 224x224 OMNIMESH integration")
    parser.add_argument("--output", type=Path, default=Path("reports/dinov2_preflight.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow a slow CPU preflight; the pilot script itself still requires CUDA")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("No CUDA device available. Pass --allow-cpu only for a download/forward smoke-test; GPU pilot requires CUDA.")

    started = time.monotonic()
    model = OmniMeshCore(
        latent_dim=128,
        image_layers=2,
        image_heads=4,
        voxel_resolution=64,
        image_backbone="dinov2_small_hf",
        pretrained_backbone=True,
        freeze_backbone=True,
    ).to(device).eval()

    dummy = torch.rand((1, 1, 3, 224, 224), dtype=torch.float32, device=device)
    with torch.inference_mode():
        tokens = model._encode_views(dummy)
        if tokens.shape != (1, 1, 256, 128):
            raise RuntimeError(f"Unexpected projected DINO patch-token shape: {tuple(tokens.shape)}")
        output = model(dummy, camera_angles=torch.zeros((1, 1, 2), device=device),
                       view_mask=torch.ones((1, 1), device=device),
                       camera_angle_mask=torch.zeros((1, 1), device=device))
        expected = (1, 1, 64, 64, 64)
        if tuple(output["occupancy_logits"].shape) != expected:
            raise RuntimeError(f"Unexpected occupancy shape: {tuple(output['occupancy_logits'].shape)}")
        if not torch.isfinite(output["occupancy_logits"]).all():
            raise RuntimeError("DINOv2 -> OMNIMESH forward produced non-finite occupancy logits")

    report = {
        "format": "omnim-dinov2-preflight-v1",
        "status": "passed",
        "model_id": DINOV2_HF_MODEL_ID,
        "revision": DINOV2_HF_REVISION,
        "license": "Apache-2.0; recheck source terms before redistribution",
        "device": str(device),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "input_shape": list(dummy.shape),
        "projected_token_shape": list(tokens.shape),
        "occupancy_shape": list(output["occupancy_logits"].shape),
        "dinov2_state_dict_sha256": state_dict_sha256(model.dinov2),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "note": "This verifies download and forward integration only. It is not a quality comparison or evidence that DINOv2 beats the native encoder on the real-photo validation set.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
