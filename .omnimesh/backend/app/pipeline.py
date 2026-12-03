from __future__ import annotations

import json
import shutil
from pathlib import Path

from .db import add_model_result, get_job, update_job
from .models.core import run_core
from .models.relief import ENGINE_ID as RELIEF_ID, ENGINE_NAME as RELIEF_NAME, run_relief
from .blender_finish import finish_glb
from .quality import technical_mesh_report, to_glb
from .settings import DATA_DIR


def _run_relief_preview(job_id: str, input_paths: list[Path], output_dir: Path, final_dir: Path) -> None:
    """Training-free fallback engine. Always labelled as a heuristic preview, never as Core."""
    update_job(job_id, status="running", progress=10, message="Relief Preview: выделяю объект на фото")
    generated_path, info = run_relief(input_paths[0], output_dir)
    update_job(job_id, progress=70, message="Relief Preview: строю 3D-рельеф и текстуру")
    final_path = final_dir / "OMNIMESH-Relief-Preview.glb"
    final_path.write_bytes(generated_path.read_bytes())
    try:
        mesh_report = technical_mesh_report(final_path)
    except Exception as exc:  # report is advisory; the GLB itself is already valid
        mesh_report = {"status": f"not_available:{type(exc).__name__}"}
    info.update({"input_views_received": len(input_paths), "input_views_used": 1})
    add_model_result(job_id, RELIEF_ID, "success", str(final_path),
                     mesh_report.get("technical_health_score"), {**info, "mesh_validation": mesh_report})
    (final_dir / "report.json").write_text(json.dumps({
        "engine": RELIEF_NAME, "mode": "heuristic_preview", "is_neural_network": False,
        "relief": info, "mesh_validation": mesh_report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    update_job(job_id, status="completed", progress=100,
               message="Relief Preview готов (эвристика по силуэту, не нейросеть)",
               final_path=str(final_path), error=None)


def run_pipeline(job_id: str) -> None:
    """Run exactly one trained model: OMNIMESH Core."""
    job = get_job(job_id)
    if not job:
        return

    input_path = Path(job["input_path"])
    job_dir = DATA_DIR / "jobs" / job_id
    input_paths = sorted(job_dir.glob("input_*"))
    if not input_paths:
        input_paths = [input_path]
    output_dir = job_dir / "core"
    final_dir = job_dir / "final"
    output_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    try:
        if job.get("profile") == "omnim_relief_preview":
            _run_relief_preview(job_id, input_paths, output_dir, final_dir)
            return
        update_job(job_id, status="running", progress=5, message="Loading OMNIMESH Core")
        update_job(job_id, progress=12, message=f"OMNIMESH Core is combining {len(input_paths)} ordered view(s)")
        metadata_path = job_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        camera_angles_degrees = metadata.get("camera_angles_degrees")
        generated_path = run_core(input_paths, output_dir, camera_angles_degrees=camera_angles_degrees)
        update_job(job_id, progress=84, message="Blender finishing (optional)")
        generated_path, blender_report = finish_glb(generated_path, job_dir / "blender")
        update_job(job_id, progress=88, message="Validating the generated 3D mesh")
        report = technical_mesh_report(generated_path)
        final_path = final_dir / "OMNIMESH-Core.glb"
        to_glb(generated_path, final_path)
        report.update({
            "engine": "OMNIMESH Core",
            "inference_mode": "single_student_checkpoint",
            "teacher_models_called_at_inference": False,
            "input_views": len(input_paths),
            "camera_angles_degrees": camera_angles_degrees,
            "blender_finish": blender_report,
        })
        add_model_result(
            job_id,
            "omnim-core",
            "success",
            str(final_path),
            report["technical_health_score"],
            report,
        )
        final_report = {
            "engine": "OMNIMESH Core",
            "architecture": "One trained student neural network",
            "inference_mode": "single_model",
            "teacher_models_called_at_inference": False,
            "input_views": len(input_paths),
            "camera_angles_degrees": camera_angles_degrees,
            "mesh_validation": report,
            "limitations": [
                "A single input image does not reveal the true hidden side of an object.",
                "Technical mesh health is not the same as visual similarity to the input image.",
            ],
        }
        (final_dir / "report.json").write_text(
            json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        update_job(
            job_id,
            status="completed",
            progress=100,
            message="OMNIMESH Core completed the 3D reconstruction",
            final_path=str(final_path),
            error=None,
        )
    except Exception as exc:
        engine_id = RELIEF_ID if job.get("profile") == "omnim_relief_preview" else "omnim-core"
        add_model_result(job_id, engine_id, "failed", error=f"{type(exc).__name__}: {exc}")
        raise
