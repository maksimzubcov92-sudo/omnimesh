from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DATA_DIR = Path(os.getenv("OMNIMESH_DATA_DIR", str(ROOT / "data"))).expanduser().resolve()
DB_RAW = os.getenv("OMNIMESH_DATABASE", str(DATA_DIR / "OMNIMESH.sqlite3"))
DB_PATH = Path(DB_RAW).expanduser().resolve()
MAX_UPLOAD_MB = int(os.getenv("OMNIMESH_MAX_UPLOAD_MB", "20"))
REGION = os.getenv("OMNIMESH_REGION", "EU").strip().upper()
USE_CASE = os.getenv("OMNIMESH_USE_CASE", "personal").strip().lower()

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_IMAGE_MIME = {"image/png", "image/jpeg", "image/webp"}

DATA_DIR.mkdir(parents=True, exist_ok=True)
(DB_PATH.parent).mkdir(parents=True, exist_ok=True)
