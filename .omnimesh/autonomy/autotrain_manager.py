"""Local-only upload manager and controller for user-provided 3D training assets."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import BinaryIO

EXTENSIONS = {".glb", ".fbx", ".obj", ".stl", ".ply"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MANIFEST_FIELDS = [
    "asset_id", "asset_path", "source", "source_url", "license", "author", "attribution",
    "commercial_use_allowed", "rights_confirmation", "category", "original_filename",
]


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from omnimesh_protocol import PIPELINE_STEPS, QUALITY_OBJECTS, STATE_FORMAT  # noqa: E402
from omnimesh_tools import detect_machine, find_blender, training_subprocess_env  # noqa: E402

QUALITY_PRESETS = dict(QUALITY_OBJECTS)   # Forge objects per quality level, one shared definition


class AutoTrainError(RuntimeError):
    pass


class AutoTrainManager:
    """Stores uploads locally and starts the actual Core preprocessing/training process."""

    def __init__(self, root: Path, workdir: Path):
        self.root = Path(root).resolve()
        self.workdir = Path(workdir).resolve()
        self.assets_root = self.root / "data" / "user_assets"
        self.files_root = self.assets_root / "files"
        self.manifest_path = self.assets_root / "manifest.csv"
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.files_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self._machine_cache: tuple[float, dict] = (0.0, {})
        self._ensure_manifest()

    def _ensure_manifest(self) -> None:
        self.assets_root.mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            with self.manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
                csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS).writeheader()

    def _read_rows(self) -> list[dict[str, str]]:
        self._ensure_manifest()
        with self.manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def assets(self) -> dict:
        rows = self._read_rows()
        visible = []
        for row in rows:
            candidate = (self.assets_root / row.get("asset_path", "")).resolve()
            if self.assets_root not in candidate.parents or not candidate.is_file():
                continue
            visible.append({
                "asset_id": row.get("asset_id", ""),
                "filename": row.get("original_filename") or candidate.name,
                "license": row.get("license", ""),
                "category": row.get("category", "uncategorized"),
                "bytes": candidate.stat().st_size,
            })
        return {"count": len(visible), "minimum": 3, "assets": visible}

    def upload_stream(self, filename: str, stream: BinaryIO, content_length: int, metadata: dict[str, str]) -> dict:
        # Serialize uploads with start/remove so the training manifest cannot
        # change halfway through preprocessing.
        with self._lock:
            return self._upload_stream_locked(filename, stream, content_length, metadata)

    def _upload_stream_locked(self, filename: str, stream: BinaryIO, content_length: int, metadata: dict[str, str]) -> dict:
        if content_length <= 0:
            raise AutoTrainError("Загружен пустой файл.")
        if content_length > MAX_UPLOAD_BYTES:
            raise AutoTrainError("Файл превышает лимит 512 МБ.")
        if self.is_running():
            raise AutoTrainError("Нельзя добавлять модели во время обучения. Дождись завершения текущего запуска.")
        clean_name = Path(str(filename).replace("\\", "/")).name
        suffix = Path(clean_name).suffix.lower()
        if not clean_name or suffix not in EXTENSIONS:
            raise AutoTrainError("Поддерживаются только GLB, FBX, OBJ, STL и PLY. Для GLTF с текстурами экспортируй GLB.")

        license_name = (metadata.get("license") or "").strip().upper()
        rights_confirmed = metadata.get("rights_confirmation", "false").strip().lower() in {"1", "true", "yes", "on"}
        commercial_allowed = metadata.get("commercial_use_allowed", "false").strip().lower() in {"1", "true", "yes", "on"}
        source = (metadata.get("source") or "").strip()
        source_url = (metadata.get("source_url") or "").strip()
        author = (metadata.get("author") or "").strip()
        attribution = (metadata.get("attribution") or "").strip()
        category = (metadata.get("category") or "uncategorized").strip().lower() or "uncategorized"

        if not rights_confirmed or not commercial_allowed:
            raise AutoTrainError("Подтверди, что у тебя есть права на обучение и коммерческое использование этого файла.")
        if license_name not in {"USER-OWNED", "CC0-1.0", "CC-BY-4.0"}:
            raise AutoTrainError("Выбери USER-OWNED, CC0-1.0 или CC-BY-4.0.")
        if license_name == "USER-OWNED":
            source = source or "User-owned upload"
            source_url = source_url or "local://user-owned-upload"
            author = author or "User attestation"
            attribution = attribution or "Uploader confirms ownership or commercial training rights."
        else:
            if not source or not source_url:
                raise AutoTrainError("Для CC0/CC-BY укажи источник и ссылку на страницу модели.")
            if license_name == "CC-BY-4.0" and (not author or not attribution):
                raise AutoTrainError("Для CC-BY 4.0 обязательны автор и текст указания авторства.")

        asset_id = f"user-{uuid.uuid4().hex[:16]}"
        relative_path = Path("files") / f"{asset_id}{suffix}"
        destination = self.assets_root / relative_path
        temporary = destination.with_suffix(destination.suffix + ".uploading")
        remaining = int(content_length)
        try:
            with temporary.open("wb") as target:
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise AutoTrainError("Передача файла оборвалась: получено меньше данных, чем заявлено.")
                    target.write(chunk)
                    remaining -= len(chunk)
            if temporary.stat().st_size != content_length:
                raise AutoTrainError("Размер загруженного файла не совпадает с заявленным.")
            os.replace(temporary, destination)
            row = {
                "asset_id": asset_id,
                "asset_path": relative_path.as_posix(),
                "source": source,
                "source_url": source_url,
                "license": license_name,
                "author": author,
                "attribution": attribution,
                "commercial_use_allowed": "true",
                "rights_confirmation": "true",
                "category": category,
                "original_filename": clean_name,
            }
            with self._lock:
                with self.manifest_path.open("a", encoding="utf-8", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS).writerow(row)
        except Exception:
            temporary.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise
        return {"ok": True, "asset_id": asset_id, "filename": clean_name, "license": license_name}

    def remove_asset(self, asset_id: str) -> dict:
        with self._lock:
            if self.is_running():
                raise AutoTrainError("Нельзя удалять модели во время подготовки датасета или обучения.")
            rows = self._read_rows()
            kept = [row for row in rows if row.get("asset_id") != asset_id]
            removed = [row for row in rows if row.get("asset_id") == asset_id]
            if not removed:
                raise AutoTrainError("Модель не найдена.")
            with self.manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerows(kept)
            for row in removed:
                path = (self.assets_root / row.get("asset_path", "")).resolve()
                if self.assets_root in path.parents:
                    path.unlink(missing_ok=True)
        return {"ok": True}

    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, epochs: int = 80, quality: str = "draft", synthetic: int | None = None) -> dict:
        with self._lock:
            if self.is_running():
                raise AutoTrainError("Обучение уже запущено.")
            if quality not in QUALITY_PRESETS:
                raise AutoTrainError("Качество должно быть draft, standard или high.")
            target = QUALITY_PRESETS[quality] if synthetic is None else max(0, min(int(synthetic), 100_000))
            asset_info = self.assets()
            if target == 0 and asset_info["count"] < asset_info["minimum"]:
                raise AutoTrainError("Для начала нужно добавить минимум 3 разных 3D-модели или включить генератор Forge.")
            machine = self.machine_info()
            # CUDA-PyTorch and Blender 4.x are installed automatically by the training pipeline,
            # so only a missing NVIDIA driver (nothing to install CUDA on) blocks the start.
            if not machine.get("cuda_available") and not machine.get("nvidia_smi"):
                raise AutoTrainError("Обучение не запущено: NVIDIA-драйвер не найден (nvidia-smi). Установи драйвер и повтори.")
            if not 1 <= int(epochs) <= 500:
                raise AutoTrainError("Число эпох должно быть от 1 до 500.")
            self.workdir.mkdir(parents=True, exist_ok=True)
            log_path = self.workdir / "auto_train.log"
            command = [sys.executable, str(self.root / "scripts" / "user_auto_train.py"),
                       "--epochs", str(int(epochs)), "--quality", quality, "--synthetic", str(target)]
            log_handle = log_path.open("w", encoding="utf-8", buffering=1)
            try:
                self._process = subprocess.Popen(
                    command, cwd=self.root, stdout=log_handle, stderr=subprocess.STDOUT,
                    env=training_subprocess_env(),
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
            finally:
                log_handle.close()
            return {"ok": True, "pid": self._process.pid, "status": "starting", "epochs": int(epochs),
                    "quality": quality, "synthetic": target}

    def machine_info(self) -> dict:
        now = time.monotonic()
        cached_at, cached = self._machine_cache
        if now - cached_at < 20:
            return cached
        info = detect_machine(import_torch=True)
        info["blender"] = find_blender()
        self._machine_cache = (now, info)
        return info

    def pipeline_summary(self) -> dict:
        """Light state.json view so the API and dashboard show the same step."""
        path = self.workdir / "state.json"
        if not path.is_file():
            return {"format": None, "current": None, "done": [], "error": None}
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"format": None, "current": None, "done": [], "error": None}
        if state.get("_pipeline") != STATE_FORMAT:
            return {"format": state.get("_pipeline"), "current": None, "done": [], "error": None}
        done = [step for step in PIPELINE_STEPS if state.get(step, {}).get("done")]
        current = next((step for step in PIPELINE_STEPS if step not in done), None)
        return {
            "format": state.get("_pipeline"),
            "current": current,
            "done": done,
            "progress": round(len(done) / len(PIPELINE_STEPS), 3),
            "error": state.get("error"),
        }

    def status(self) -> dict:
        process = self._process
        running = bool(process and process.poll() is None)
        code = None if running or process is None else process.returncode
        return {
            "running": running,
            "pid": process.pid if running else None,
            "exit_code": code,
            "assets": self.assets(),
            "machine": self.machine_info(),
            "pipeline": self.pipeline_summary(),
        }
