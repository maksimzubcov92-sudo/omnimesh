#!/usr/bin/env python3
"""Verified, resumable HTTP downloader shared by the PyTorch and Blender installers.

Features:
- Parallel HTTP Range downloads when the server supports them.
- Persistent chunks and byte-level resume inside an interrupted chunk.
- Sequential Range-resume fallback for servers that do not support parallel ranges.
- Retries, live speed/ETA/progress, and mandatory SHA-256 verification.
- Atomic final-file replacement: an incomplete file is never exposed as the target.

The connection count can be set with OMNIMESH_DOWNLOAD_WORKERS (1-12, default 6).
Only Python's standard library is required.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

CHUNK_SIZE = 32 * 1024 * 1024
READ_SIZE = 1024 * 1024
DEFAULT_WORKERS = 6
USER_AGENT = "OMNIMESH-Setup/2.0 (resumable downloader)"


class DownloadError(RuntimeError):
    """The download could not be completed or verified."""


class RangeUnsupported(DownloadError):
    """The remote server ignored or rejected an HTTP Range request."""


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    merged = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if headers:
        merged.update(headers)
    return urllib.request.Request(url, headers=merged)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(READ_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _content_range(value: str | None) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", value or "", flags=re.I)
    return tuple(map(int, match.groups())) if match else None


def _probe(url: str, timeout: int) -> tuple[int, bool]:
    """Return (remote size, supports_range) without downloading the file."""
    request = _request(url, {"Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - URL comes from trusted project indexes
            status = response.getcode()
            if status == 206:
                parsed = _content_range(response.headers.get("Content-Range"))
                if parsed and parsed[0] == 0 and parsed[1] == 0:
                    return parsed[2], True
                raise DownloadError("Сервер вернул некорректный Content-Range при проверке файла.")
            if status == 200:
                size = int(response.headers.get("Content-Length") or 0)
                if size > 0:
                    return size, False
                raise DownloadError("Сервер не сообщил размер файла (Content-Length отсутствует).")
            raise DownloadError(f"Неожиданный HTTP-код при проверке файла: {status}.")
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            raise DownloadError("Сервер отклонил проверочный Range-запрос (HTTP 416).") from exc
        raise DownloadError(f"Не удалось проверить файл: HTTP {exc.code} {exc.reason}.") from exc
    except (OSError, TimeoutError) as exc:
        raise DownloadError(f"Не удалось проверить соединение: {type(exc).__name__}: {exc}") from exc


class _Progress:
    def __init__(self, total: int, label: str, logger: Callable[[str], None]):
        self.total = total
        self.label = label
        self.logger = logger
        self.started = time.monotonic()
        self.last_print = 0.0
        self.last_percent = -1
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()
        self.tty = bool(getattr(sys.stdout, "isatty", lambda: False)())

    def set(self, key: str, count: int) -> None:
        with self.lock:
            self.counts[key] = max(0, count)

    def current(self) -> int:
        with self.lock:
            return min(self.total, sum(self.counts.values()))

    def render(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_print < 0.45:
            return
        done = self.current()
        elapsed = max(0.001, now - self.started)
        speed = done / elapsed
        percent = min(100, int(done * 100 / max(1, self.total)))
        eta = (self.total - done) / speed if speed > 1 else math.inf
        speed_text = f"{speed / (1024 * 1024):.1f} МБ/с"
        eta_text = _format_eta(eta)
        line = (f"{self.label}: {percent:3d}% · {done / 2**30:.2f}/{self.total / 2**30:.2f} ГБ"
                f" · {speed_text} · осталось {eta_text}")
        if self.tty:
            print("\r" + line, end="", flush=True)
        elif force or percent >= self.last_percent + 2 or percent == 100:
            self.logger(line)
        self.last_print = now
        self.last_percent = percent

    def finish(self) -> None:
        self.render(force=True)
        if self.tty:
            print(flush=True)


def _format_eta(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "—"
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} с"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} мин {sec:02d} с"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} ч {minutes:02d} мин"


def _download_range(url: str, start: int, end: int, part: Path, key: str,
                    progress: _Progress, timeout: int, retries: int) -> None:
    expected = end - start + 1
    part.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries + 1):
        current = part.stat().st_size if part.exists() else 0
        if current > expected:
            part.unlink(missing_ok=True)
            current = 0
        progress.set(key, current)
        if current == expected:
            return
        offset = start + current
        request = _request(url, {"Range": f"bytes={offset}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                if response.getcode() != 206:
                    raise RangeUnsupported("Сервер перестал поддерживать HTTP Range; переключаюсь на последовательную докачку.")
                parsed = _content_range(response.headers.get("Content-Range"))
                if not parsed or parsed[0] != offset or parsed[1] > end:
                    raise RangeUnsupported("Сервер вернул неверный диапазон байтов; переключаюсь на последовательную докачку.")
                mode = "ab" if current else "wb"
                with part.open(mode) as handle:
                    while True:
                        block = response.read(READ_SIZE)
                        if not block:
                            break
                        handle.write(block)
                        current += len(block)
                        progress.set(key, current)
            if current == expected:
                return
            if current > expected:
                part.unlink(missing_ok=True)
                current = 0
                progress.set(key, 0)
                raise DownloadError("Сервер передал больше байтов, чем запрошено для части файла.")
            raise ConnectionError(f"Соединение оборвалось: получено {current}/{expected} байт части.")
        except RangeUnsupported:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 425, 429) and exc.code < 500:
                raise DownloadError(f"Сервер отклонил диапазон {start}-{end}: HTTP {exc.code} {exc.reason}.") from exc
            if attempt >= retries:
                raise DownloadError(f"Не удалось скачать часть {start}-{end}: HTTP {exc.code} {exc.reason}.") from exc
            time.sleep(min(2 ** attempt, 12))
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, EOFError, ConnectionError) as exc:
            if attempt >= retries:
                raise DownloadError(f"Не удалось скачать часть {start}-{end}: {exc}") from exc
            time.sleep(min(2 ** attempt, 12))


def _download_parallel(url: str, size: int, parts_dir: Path, progress: _Progress,
                       workers: int, chunk_size: int, timeout: int, retries: int) -> None:
    futures: dict[Future[None], str] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="omnimesh-download") as pool:
        for index, start in enumerate(range(0, size, chunk_size)):
            end = min(size - 1, start + chunk_size - 1)
            key = f"{index:05d}"
            part = parts_dir / f"{key}.part"
            expected = end - start + 1
            if part.is_file() and part.stat().st_size == expected:
                progress.set(key, expected)
                continue
            temp = parts_dir / f"{key}.tmp"
            futures[pool.submit(_download_range, url, start, end, temp, key, progress, timeout, retries)] = key
        pending = set(futures)
        first_error: BaseException | None = None
        while pending:
            done, pending = wait(pending, timeout=0.4, return_when=FIRST_COMPLETED)
            progress.render()
            for future in done:
                try:
                    future.result()
                    key = futures[future]
                    index = int(key)
                    start = index * chunk_size
                    end = min(size, start + chunk_size)
                    temp = parts_dir / f"{key}.tmp"
                    part = parts_dir / f"{key}.part"
                    if temp.stat().st_size != end - start:
                        raise DownloadError(f"Размер части {key} не совпадает с ожидаемым.")
                    os.replace(temp, part)
                except BaseException as exc:  # retain completed chunks for retry/resume
                    if first_error is None:
                        first_error = exc
        if first_error:
            raise first_error


def _download_sequential(url: str, size: int, partial: Path, progress: _Progress,
                         timeout: int, retries: int) -> None:
    partial.parent.mkdir(parents=True, exist_ok=True)
    key = "sequential"
    range_enabled = True
    for attempt in range(retries + 1):
        current = partial.stat().st_size if partial.exists() else 0
        if current and not range_enabled:
            partial.unlink(missing_ok=True)
            current = 0
        if current > size:
            partial.unlink(missing_ok=True)
            current = 0
        progress.set(key, current)
        if current == size:
            return
        headers = {"Range": f"bytes={current}-"} if current and range_enabled else {}
        request = _request(url, headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                status = response.getcode()
                if current and status != 206:
                    # Server ignored Range. Restart from byte zero and stop sending Range headers.
                    partial.unlink(missing_ok=True)
                    progress.set(key, 0)
                    range_enabled = False
                    continue
                if current:
                    parsed = _content_range(response.headers.get("Content-Range"))
                    if not parsed or parsed[0] != current:
                        partial.unlink(missing_ok=True)
                        progress.set(key, 0)
                        continue
                mode = "ab" if current else "wb"
                with partial.open(mode) as handle:
                    while True:
                        block = response.read(READ_SIZE)
                        if not block:
                            break
                        handle.write(block)
                        current += len(block)
                        progress.set(key, current)
            if current == size:
                return
            if current > size:
                partial.unlink(missing_ok=True)
                raise DownloadError("Сервер передал больше данных, чем указано в Content-Length.")
            raise ConnectionError(f"Соединение оборвалось: получено {current}/{size} байт.")
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 425, 429) and exc.code < 500:
                raise DownloadError(f"Сервер отклонил загрузку: HTTP {exc.code} {exc.reason}.") from exc
            if attempt >= retries:
                raise DownloadError(f"Не удалось завершить загрузку: HTTP {exc.code} {exc.reason}.") from exc
            time.sleep(min(2 ** attempt, 12))
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, EOFError, ConnectionError) as exc:
            if attempt >= retries:
                raise DownloadError(f"Не удалось завершить загрузку: {exc}") from exc
            time.sleep(min(2 ** attempt, 12))


def download_file(url: str, target: Path, expected_sha256: str, *,
                  label: str = "Загрузка", logger: Callable[[str], None] | None = None,
                  workers: int | None = None, chunk_size: int = CHUNK_SIZE,
                  timeout: int = 60, retries: int = 8) -> Path:
    """Download ``url`` to ``target``, resume partial work, and verify SHA-256.

    Completed range chunks survive process exits. Partial chunks resume from the last written
    byte when the server supports Range. A valid existing target is reused immediately.
    """
    if not expected_sha256 or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256.strip()):
        raise ValueError("Для безопасной загрузки требуется корректная SHA-256.")
    expected_sha256 = expected_sha256.lower().strip()
    logger = logger or (lambda message: print(message, flush=True))
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if sha256_file(target) == expected_sha256:
            logger(f"Уже загружено и проверено: {target.name}")
            return target
        logger("Найден неполный или повреждённый файл; удаляю его и загружаю заново.")
        target.unlink(missing_ok=True)

    if workers is None:
        try:
            workers = int(os.getenv("OMNIMESH_DOWNLOAD_WORKERS", str(DEFAULT_WORKERS)))
        except ValueError:
            workers = DEFAULT_WORKERS
    workers = max(1, min(12, workers))
    chunk_size = max(4 * 1024 * 1024, int(chunk_size))
    parts_dir = target.parent / f".{target.name}.parts"
    partial = target.parent / f".{target.name}.download.part"

    logger(f"Проверяю сервер и размер файла: {target.name}")
    size, supports_range = _probe(url, timeout)
    if size <= 0:
        raise DownloadError("Размер файла равен нулю или не определён.")
    manifest = {"url": url, "size": size, "sha256": expected_sha256, "chunk_size": chunk_size}
    manifest_file = parts_dir / "manifest.json"
    try:
        old_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old_manifest = None
    if old_manifest != manifest:
        shutil.rmtree(parts_dir, ignore_errors=True)
        partial.unlink(missing_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # A bad digest can only be caused by a stale/corrupt cache or a broken CDN response.
    for integrity_attempt in range(2):
        progress = _Progress(size, label, logger)
        try:
            if supports_range:
                try:
                    _download_parallel(url, size, parts_dir, progress, workers, chunk_size, timeout, retries)
                    progress.finish()
                    assembling = target.parent / f".{target.name}.assembling"
                    with assembling.open("wb") as out:
                        chunk_count = math.ceil(size / chunk_size)
                        for index in range(chunk_count):
                            part = parts_dir / f"{index:05d}.part"
                            expected_part = min(chunk_size, size - index * chunk_size)
                            if not part.is_file() or part.stat().st_size != expected_part:
                                raise DownloadError(f"Часть {index + 1}/{chunk_count} отсутствует или повреждена.")
                            with part.open("rb") as src:
                                shutil.copyfileobj(src, out, length=READ_SIZE)
                    if assembling.stat().st_size != size:
                        raise DownloadError("Собранный файл имеет неправильный размер.")
                except RangeUnsupported as exc:
                    logger(f"{exc} Использую один поток с докачкой.")
                    for stale in parts_dir.glob("*.tmp"):
                        stale.unlink(missing_ok=True)
                    progress = _Progress(size, label, logger)
                    _download_sequential(url, size, partial, progress, timeout, retries)
                    progress.finish()
                    assembling = partial
            else:
                logger("Сервер не поддерживает параллельные диапазоны; включена последовательная докачка.")
                _download_sequential(url, size, partial, progress, timeout, retries)
                progress.finish()
                assembling = partial

            actual = sha256_file(assembling)
            if actual != expected_sha256:
                assembling.unlink(missing_ok=True)
                if integrity_attempt == 0:
                    logger("SHA-256 не совпала. Очищаю части и выполняю одну полную повторную загрузку.")
                    shutil.rmtree(parts_dir, ignore_errors=True)
                    partial.unlink(missing_ok=True)
                    parts_dir.mkdir(parents=True, exist_ok=True)
                    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                    continue
                raise DownloadError(f"SHA-256 не совпала: ожидалась {expected_sha256}, получена {actual}. Файл не установлен.")
            os.replace(assembling, target)
            shutil.rmtree(parts_dir, ignore_errors=True)
            partial.unlink(missing_ok=True)
            logger(f"SHA-256 совпала: {actual}")
            return target
        except Exception:
            assembling_path = target.parent / f".{target.name}.assembling"
            assembling_path.unlink(missing_ok=True)
            raise
    raise DownloadError("Не удалось загрузить файл после повторной проверки целостности.")


class _WheelLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            for key, value in attrs:
                if key.lower() == "href" and value:
                    self.hrefs.append(value)
                    break


def resolve_torch_wheel(index_url: str) -> tuple[str, str, str, str]:
    """Select the newest torch wheel compatible with the running Python/platform.

    The returned tuple is (download URL, version, SHA-256, filename). Uses the official
    PyTorch PEP 503 simple index and the interpreter's wheel compatibility tags.
    """
    try:
        try:
            from packaging.tags import sys_tags
            from packaging.utils import canonicalize_name, parse_wheel_filename
            from packaging.version import Version
        except ImportError:  # pip vendors packaging even in minimal venvs
            from pip._vendor.packaging.tags import sys_tags
            from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
            from pip._vendor.packaging.version import Version
    except ImportError as exc:
        raise DownloadError("Не найден модуль packaging для выбора совместимого PyTorch wheel.") from exc

    simple_url = index_url.rstrip("/") + "/torch/"
    try:
        with urllib.request.urlopen(_request(simple_url), timeout=30) as response:  # noqa: S310 - official configured PyTorch index
            html = response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        raise DownloadError(f"Не удалось получить список PyTorch wheel: {exc}") from exc

    parser = _WheelLinks()
    parser.feed(html)
    supported = set(sys_tags())
    candidates: list[tuple[object, str, str, str]] = []
    for href in parser.hrefs:
        absolute = urllib.parse.urljoin(simple_url, href)
        parsed = urllib.parse.urlsplit(absolute)
        filename = urllib.parse.unquote(Path(parsed.path).name)
        if not filename.endswith(".whl"):
            continue
        fragment = urllib.parse.parse_qs(parsed.fragment)
        digest = (fragment.get("sha256") or [None])[0]
        if not digest or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            continue
        try:
            name, version, _build, tags = parse_wheel_filename(filename)
        except (ValueError, TypeError):
            continue
        if canonicalize_name(name) != "torch" or not supported.intersection(tags):
            continue
        candidates.append((Version(str(version)), absolute.split("#", 1)[0], digest.lower(), filename))

    if not candidates:
        raise LookupError(f"В индексе {index_url} нет wheel-файла PyTorch для Python {sys.version_info.major}.{sys.version_info.minor} и этой платформы.")
    _version, url, digest, filename = max(candidates, key=lambda item: item[0])
    return url, str(_version), digest, filename
