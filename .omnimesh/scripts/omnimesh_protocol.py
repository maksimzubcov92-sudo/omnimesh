"""Shared pipeline protocol for every OMNIMESH component.

The launcher writes ``state.json``, the dashboard bridge reads it, and the
upload manager decides how many Forge objects a quality preset needs. These
values used to be copied into several files (and could drift). Keep the single
canonical definition here so scripts, API and UI always speak the same steps.
"""
from __future__ import annotations

# Marker written by scripts/user_auto_train.py before the first step starts.
STATE_FORMAT = "user-assets-v1"

# Ordered Auto Train steps. Both the launcher and the dashboard bridge iterate
# this exact list; adding a step here makes it visible everywhere at once.
PIPELINE_STEPS: tuple[str, ...] = (
    "environment",
    "forge",
    "audit",
    "clean",
    "render",
    "dataset",
    "train",
    "package",
)

PIPELINE_LABELS_RU: dict[str, str] = {
    "environment": "Проверка GPU и Blender",
    "forge": "Генерация Forge-объектов",
    "audit": "Проверка лицензий моделей",
    "clean": "Проверка 3D-геометрии",
    "render": "Создание обучающих ракурсов",
    "dataset": "Подготовка датасета",
    "train": "Обучение на NVIDIA GPU",
    "package": "Сохранение checkpoint-кандидата",
}

# How many licence-free Forge objects each quality level targets. The views,
# resolution and Cycles samples live in scripts/user_auto_train.py because they
# are only consumed by the launcher.
QUALITY_OBJECTS: dict[str, int] = {
    "draft": 150,
    "standard": 1200,
    "high": 4000,
}
