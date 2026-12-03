from __future__ import annotations

import json
import math
import shutil
import uuid
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .db import add_feedback, create_job, get_job, init_db, update_job
from .models.core import core_status
from .quality import analyze_input_image
from .settings import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_IMAGE_MIME, DATA_DIR, MAX_UPLOAD_MB

MAX_IMAGE_COUNT = 4
MAX_TOTAL_UPLOAD_MB = MAX_UPLOAD_MB * 2


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="OMNIMESH", version="0.6.2", lifespan=lifespan)
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


def normalize_view_angles(raw: str | None, view_count: int) -> list[list[float] | None]:
    """Validate optional per-view camera poses in degrees.

    ``None`` means unknown. The API must never fabricate a turntable pose for
    photographs whose capture angles were not supplied by the user.
    """
    if raw is None or not raw.strip():
        return [None for _ in range(view_count)]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("view_angles must be valid JSON") from exc
    if not isinstance(parsed, list) or len(parsed) != view_count:
        raise ValueError(f"view_angles must contain exactly {view_count} null or [azimuth,elevation] entries")
    result: list[list[float] | None] = []
    for index, pair in enumerate(parsed):
        if pair is None or pair == "":
            result.append(None)
            continue
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"view_angles[{index}] must be null or [azimuth,elevation]")
        try:
            azimuth, elevation = float(pair[0]), float(pair[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"view_angles[{index}] must contain numeric degrees") from exc
        if not math.isfinite(azimuth) or not math.isfinite(elevation):
            raise ValueError(f"view_angles[{index}] contains a non-finite value")
        if not 0.0 <= azimuth <= 360.0 or not -90.0 <= elevation <= 90.0:
            raise ValueError(f"view_angles[{index}] is outside azimuth 0..360 / elevation -90..90")
        result.append([azimuth, elevation])
    return result


class FeedbackPayload(BaseModel):
    rating: int = Field(ge=1, le=5)
    note: str = Field(default="", max_length=1000)
    training_consent: bool = False


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "OMNIMESH", "version": "0.6.2"}


@app.get("/api/core")
def get_core_status():
    return core_status()


def _run_job_safely(job_id: str) -> None:
    try:
        from .pipeline import run_pipeline
        run_pipeline(job_id)
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            progress=100,
            message="OMNIMESH Core generation failed",
            error=f"{type(exc).__name__}: {exc}",
        )


@app.post("/api/jobs")
async def submit_job(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(default=[]),
    file: UploadFile | None = File(default=None),
    view_angles: str | None = Form(default=None),
):
    status = core_status()
    use_preview = not status["ready"] and bool((status.get("preview") or {}).get("available"))
    if not status["ready"] and not use_preview:
        raise HTTPException(503, status["message"])

    incoming = list(files)
    if file is not None:
        incoming.append(file)
    if not 1 <= len(incoming) <= MAX_IMAGE_COUNT:
        raise HTTPException(400, f"Загрузи от 1 до {MAX_IMAGE_COUNT} фотографий одного объекта.")
    try:
        normalized_angles = normalize_view_angles(view_angles, len(incoming))
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc

    job_id = uuid.uuid4().hex
    job_dir = DATA_DIR / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    saved_paths: list[Path] = []
    image_reports: list[dict] = []
    total_size = 0
    try:
        for index, upload in enumerate(incoming):
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in ALLOWED_IMAGE_EXTENSIONS or (upload.content_type and upload.content_type not in ALLOWED_IMAGE_MIME):
                raise HTTPException(415, "Допустимы только PNG, JPG и WEBP.")
            input_path = job_dir / f"input_{index:02d}{suffix}"
            size = 0
            with input_path.open("wb") as target:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    total_size += len(chunk)
                    if size > MAX_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(413, f"Одна фотография превышает {MAX_UPLOAD_MB} МБ.")
                    if total_size > MAX_TOTAL_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(413, f"Общий размер фотографий превышает {MAX_TOTAL_UPLOAD_MB} МБ.")
                    target.write(chunk)
            with Image.open(input_path) as image:
                image.verify()
            saved_paths.append(input_path)
            image_reports.append(analyze_input_image(input_path))
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(415, f"Файл изображения повреждён или не поддерживается: {type(exc).__name__}.")
    finally:
        for upload in incoming:
            await upload.close()

    if not saved_paths:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(400, "Не удалось сохранить изображения.")

    (job_dir / "metadata.json").write_text(
        json.dumps({"camera_angles_degrees": normalized_angles}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    create_job(job_id, "omnim_relief_preview" if use_preview else "omnim_core", saved_paths[0])
    background_tasks.add_task(_run_job_safely, job_id)
    warnings = [
        {"image_index": index + 1, "warnings": report["warnings"], "report": report}
        for index, report in enumerate(image_reports) if report["warnings"]
    ]
    return {
        "job_id": job_id,
        "status": "queued",
        "engine": "OMNIMESH Relief Preview" if use_preview else "OMNIMESH Core",
        "is_neural_network": not use_preview,
        "input_views": len(saved_paths),
        "camera_angles_degrees": normalized_angles,
        "camera_pose_known_count": sum(angle is not None for angle in normalized_angles),
        "image_warnings": warnings,
        "view_order_hint": "Укажи реальный ракурс только если он тебе известен. Неизвестные ракурсы остаются неизвестными; система не придумывает углы.",
    }


@app.post("/api/jobs/{job_id}/feedback")
def submit_feedback(job_id: str, payload: FeedbackPayload):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Задача не найдена.")
    if job["status"] != "completed":
        raise HTTPException(409, "Оценить можно только завершённую генерацию.")
    archived_path = None
    job_dir = DATA_DIR / "jobs" / job_id
    input_paths = sorted(job_dir.glob("input_*"))
    if payload.training_consent:
        # Consent is explicit and optional. Store a review sample locally; it is
        # not automatically inserted into supervised training because no 3D GT
        # or independent quality label exists for a user-generated result.
        archive_dir = DATA_DIR / "feedback" / "consented" / job_id
        archive_dir.mkdir(parents=True, exist_ok=True)
        copied_inputs = []
        for source in input_paths:
            if source.is_file():
                destination = archive_dir / source.name
                shutil.copy2(source, destination)
                copied_inputs.append(destination.name)
        result_path = Path(job["final_path"]) if job.get("final_path") else None
        if result_path and result_path.is_file():
            shutil.copy2(result_path, archive_dir / "OMNIMESH-Core.glb")
        report_path = result_path.parent / "report.json" if result_path else None
        if report_path and report_path.is_file():
            shutil.copy2(report_path, archive_dir / "report.json")
        metadata = {
            "job_id": job_id,
            "consent": True,
            "consent_recorded_at": datetime.now(timezone.utc).isoformat(),
            "rating": payload.rating,
            "note": payload.note.strip(),
            "uploaded_images": copied_inputs,
            "model_output": "OMNIMESH-Core.glb" if (archive_dir / "OMNIMESH-Core.glb").is_file() else None,
            "training_status": "review_queue_only",
            "training_note": "This sample has no verified ground-truth 3D mesh; do not treat rating alone as a supervised target.",
        }
        (archive_dir / "feedback.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        archived_path = str(archive_dir)
    try:
        add_feedback(job_id, payload.rating, payload.note.strip(), payload.training_consent)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc

    # Once the user has made the optional feedback choice, remove the transient
    # job inputs. An opted-in copy, if any, is kept in the local review queue.
    for source in input_paths:
        source.unlink(missing_ok=True)
    return {
        "saved": True,
        "training_consent": payload.training_consent,
        "archived_for_review": bool(archived_path),
        "message": (
            "Оценка и разрешённые фото/результат сохранены локально в очереди ручной проверки. Они не добавляются в обучение автоматически: для этого нужна проверенная 3D-разметка."
            if payload.training_consent else
            "Оценка сохранена локально. Согласие на использование фото не дано, поэтому загруженные исходные фото удалены после сохранения оценки."
        ),
    }


@app.get("/api/attribution")
def attribution():
    path = DATA_DIR / "ATTRIBUTION.md"
    if not path.is_file():
        raise HTTPException(404, "Пока нет реестра атрибуции: он создаётся после подготовки лицензированного датасета.")
    return FileResponse(path, media_type="text/markdown", filename="OMNIMESH-ATTRIBUTION.md")


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Задача не найдена.")
    job["input_path"] = None
    job["final_path"] = None if not job["final_path"] else f"/api/jobs/{job_id}/asset"
    for result in job["results"]:
        result["output_path"] = f"/api/jobs/{job_id}/asset" if result["output_path"] else None
    return job


@app.get("/api/jobs/{job_id}/asset")
def job_asset(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Задача не найдена.")
    path = Path(job["final_path"]) if job["final_path"] else None
    if not path or not path.is_file():
        raise HTTPException(404, "3D-модель ещё не готова.")
    return FileResponse(path, media_type="model/gltf-binary", filename=path.name, content_disposition_type="inline")


@app.get("/api/jobs/{job_id}/report")
def job_report(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Задача не найдена.")
    if not job["final_path"]:
        raise HTTPException(404, "Отчёт ещё не готов.")
    report_path = Path(job["final_path"]).parent / "report.json"
    if not report_path.is_file():
        raise HTTPException(404, "Отчёт недоступен.")
    return FileResponse(report_path, media_type="application/json", filename="OMNIMESH-report.json")
