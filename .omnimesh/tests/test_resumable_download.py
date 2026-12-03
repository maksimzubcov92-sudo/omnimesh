from __future__ import annotations

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from resumable_download import DownloadError, download_file


class _FileServer(BaseHTTPRequestHandler):
    payload = b""
    ignore_range = False
    cut_once = False
    cut_done = False
    requests: list[tuple[int, int]] = []

    def log_message(self, *_args):
        pass

    def do_GET(self):  # noqa: N802
        header = self.headers.get("Range")
        if self.ignore_range or not header:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
            self.end_headers()
            self.wfile.write(self.payload)
            self.wfile.flush()
            return

        try:
            first, last = map(int, header.removeprefix("bytes=").split("-", 1))
        except ValueError:
            self.send_error(400)
            return
        last = min(last if last >= first else len(self.payload) - 1, len(self.payload) - 1)
        self.requests.append((first, last))
        body = self.payload[first:last + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Range", f"bytes {first}-{last}/{len(self.payload)}")
        self.end_headers()
        if self.cut_once and not self.cut_done and len(body) > 1024:
            type(self).cut_done = True
            self.wfile.write(body[:len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)
        self.wfile.flush()


@pytest.fixture
def file_server():
    class Handler(_FileServer):
        pass

    Handler.payload = bytes((n * 37 + 11) % 256 for n in range(9 * 1024 * 1024 + 317))
    Handler.ignore_range = False
    Handler.cut_once = False
    Handler.cut_done = False
    Handler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/payload.bin", Handler
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_parallel_ranges_download_and_sha256(tmp_path: Path, file_server):
    url, handler = file_server
    target = tmp_path / "payload.bin"
    digest = hashlib.sha256(handler.payload).hexdigest()
    messages = []
    result = download_file(url, target, digest, label="test", logger=messages.append,
                           workers=3, chunk_size=4 * 1024 * 1024, timeout=5, retries=2)
    assert result == target
    assert target.read_bytes() == handler.payload
    assert len(handler.requests) >= 3
    assert any("SHA-256 совпала" in item for item in messages)


def test_interrupted_range_resumes_from_last_byte(tmp_path: Path, file_server):
    url, handler = file_server
    handler.cut_once = True
    target = tmp_path / "resumed.bin"
    digest = hashlib.sha256(handler.payload).hexdigest()
    download_file(url, target, digest, logger=lambda _message: None,
                  workers=2, chunk_size=4 * 1024 * 1024, timeout=5, retries=3)
    assert target.read_bytes() == handler.payload
    assert handler.cut_done
    # After the forced connection cut, the retry should request a suffix instead of the full chunk.
    assert any(start > 0 for start, _end in handler.requests)


def test_server_without_range_falls_back_to_sequential(tmp_path: Path, file_server):
    url, handler = file_server
    handler.ignore_range = True
    target = tmp_path / "sequential.bin"
    digest = hashlib.sha256(handler.payload).hexdigest()
    messages = []
    download_file(url, target, digest, logger=messages.append,
                  workers=4, chunk_size=4 * 1024 * 1024, timeout=5, retries=2)
    assert target.read_bytes() == handler.payload
    assert any("последовательная докачка" in item for item in messages)


def test_bad_sha256_never_replaces_target(tmp_path: Path, file_server):
    url, handler = file_server
    target = tmp_path / "bad.bin"
    with pytest.raises(DownloadError, match="SHA-256"):
        download_file(url, target, "0" * 64, logger=lambda _message: None,
                      workers=3, chunk_size=4 * 1024 * 1024, timeout=5, retries=1)
    assert not target.exists()


def test_torch_wheel_resolver_selects_latest_compatible_and_keeps_index_hash(monkeypatch):
    import urllib.parse
    from packaging.tags import sys_tags

    from resumable_download import resolve_torch_wheel

    compatible = str(next(iter(sys_tags())))
    good_old = f"torch-2.13.0+cu130-{compatible}.whl"
    good_new = f"torch-2.14.1+cu130-{compatible}.whl"
    wrong_platform = "torch-2.99.0+cu130-cp999-cp999-win_amd64.whl"
    h1, h2 = "a" * 64, "b" * 64
    page = (
        f'<a href="{urllib.parse.quote(good_old, safe="-")}#sha256={h1}">old</a>'
        f'<a href="{urllib.parse.quote(good_new, safe="-")}#sha256={h2}">new</a>'
        f'<a href="{wrong_platform}#sha256={"c" * 64}">wrong</a>'
    ).encode()

    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            pass
        def read(self):
            return page

    monkeypatch.setattr("resumable_download.urllib.request.urlopen", lambda *_args, **_kwargs: Response())
    url, version, digest, filename = resolve_torch_wheel("https://download.pytorch.org/whl/cu130")
    assert version == "2.14.1+cu130"
    assert digest == h2
    assert filename == good_new
    assert url.startswith("https://download.pytorch.org/whl/cu130/torch/")


def test_existing_chunk_state_is_reused_after_restart(tmp_path: Path, file_server):
    url, handler = file_server
    target = tmp_path / "persist.bin"
    chunk_size = 4 * 1024 * 1024
    digest = hashlib.sha256(handler.payload).hexdigest()
    parts = tmp_path / f".{target.name}.parts"
    parts.mkdir()
    manifest = {"url": url, "size": len(handler.payload), "sha256": digest, "chunk_size": chunk_size}
    (parts / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (parts / "00000.part").write_bytes(handler.payload[:chunk_size])
    offset = chunk_size + 1024 * 1024
    (parts / "00001.tmp").write_bytes(handler.payload[chunk_size:offset])

    download_file(url, target, digest, logger=lambda _message: None,
                  workers=2, chunk_size=chunk_size, timeout=5, retries=2)
    assert target.read_bytes() == handler.payload
    requested_starts = [start for start, _end in handler.requests]
    assert not any(start == 0 and end > 0 for start, end in handler.requests)  # only the one-byte probe starts at zero
    assert offset in requested_starts  # unfinished chunk continues at its saved byte offset
    assert 8 * 1024 * 1024 in requested_starts  # final chunk is downloaded independently
