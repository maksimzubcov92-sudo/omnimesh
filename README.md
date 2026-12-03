# OMNIMESH

Локальная студия «фото → 3D» и пайплайн обучения собственной модели: FastAPI-бэкенд,
веб-интерфейс, генерация синтетических данных (OmniMesh Forge) и обучение сети.

## Быстрый старт

Требуется Windows и Python 3.11+.

```
Start.bat        # установит окружение и зависимости, запустит локальную студию
Auto Train.bat   # установит CUDA-PyTorch и Blender, откроет панель автообучения
```

`Start.bat` сам создаёт `.venv` и скачивает зависимости. Портативный Blender и CUDA-PyTorch
ставятся один раз при первом запуске `Auto Train.bat`.

## Команды

```
omnimesh setup                      # установка окружения без панели
omnimesh doctor                     # проверка окружения
omnimesh forge --count 500          # генерация синтетических объектов
omnimesh selftest                   # сквозная проверка: объект -> рендер -> датасет
omnimesh train --quality standard --epochs 80
```

## Структура

| Путь | Назначение |
| --- | --- |
| `.omnimesh/backend` | FastAPI-приложение, пайплайн обработки |
| `.omnimesh/frontend` | веб-интерфейс студии |
| `.omnimesh/autonomy` | панель и агент автообучения |
| `.omnimesh/training/omnim_core` | модель, датасет, рендер и обучение |
| `.omnimesh/scripts` | launcher'ы, установка окружения, CLI |
| `.omnimesh/tests` | pytest-тесты |

Подробнее о генерации данных — в [`.omnimesh/FORGE.md`](.omnimesh/FORGE.md).

## Что не хранится в репозитории

Виртуальное окружение, портативный Blender, сгенерированные датасеты/рендеры и веса моделей
исключены через `.gitignore` — они создаются заново локальными скриптами.
