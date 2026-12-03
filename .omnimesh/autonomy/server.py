"""Zero-dependency dashboard server (stdlib only): static page + SSE event stream + control API."""
from __future__ import annotations

import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .events import EventBus

STATIC = Path(__file__).with_name("dashboard.html")


class Hub:
    """Named channels (sandbox / core), each with an event bus and optional controller."""

    def __init__(self):
        self.channels: dict[str, dict] = {}

    def add(self, name: str, title: str, bus: EventBus, controller=None, autotrain=None):
        self.channels[name] = {"title": title, "bus": bus, "ctl": controller, "autotrain": autotrain}


def make_handler(hub: Hub):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            raw = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _chan(self, q):
            name = (q.get("ch") or [next(iter(hub.channels), "sandbox")])[0]
            return hub.channels.get(name)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                raw = STATIC.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif u.path == "/api/channels":
                self._json([{"name": n, "title": c["title"], "controllable": c["ctl"] is not None} for n, c in hub.channels.items()])
            elif u.path == "/api/backlog":
                c = self._chan(q)
                if not c:
                    return self._json([], 404)
                self._json(c["bus"].backlog())
            elif u.path == "/api/core/live":
                c = self._chan(q)
                if not c:
                    return self._json({"error": "core channel unavailable"}, 404)
                self._json({
                    "training": getattr(c["bus"], "core_live_state", {}),
                    "gpu": getattr(c["bus"], "core_gpu_state", {}),
                    "preview_available": bool(getattr(c["bus"], "core_preview_path", None)),
                })
            elif u.path == "/api/autotrain/assets":
                c = self._chan(q)
                manager = c.get("autotrain") if c else None
                if not manager:
                    return self._json({"error": "Auto Train manager unavailable"}, 404)
                return self._json(manager.assets())
            elif u.path == "/api/autotrain/status":
                c = self._chan(q)
                manager = c.get("autotrain") if c else None
                if not manager:
                    return self._json({"error": "Auto Train manager unavailable"}, 404)
                return self._json(manager.status())
            elif u.path == "/api/core/preview":
                c = self._chan(q)
                preview = getattr(c["bus"], "core_preview_path", None) if c else None
                if not preview or not Path(preview).is_file():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                path = Path(preview)
                raw = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
            elif u.path == "/events":
                c = self._chan(q)
                if not c:
                    self.send_response(404)
                    self.end_headers()
                    return
                last = int((q.get("last") or ["0"])[0])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    while True:
                        evs = c["bus"].since(last, 10.0)
                        if not evs:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        for e in evs:
                            self.wfile.write(f"id: {e['id']}\ndata: {json.dumps(e, ensure_ascii=False, separators=(',', ':'))}\n\n".encode())
                            last = e["id"]
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            c = self._chan(q)
            manager = c.get("autotrain") if c else None

            if u.path == "/api/autotrain/upload":
                if not manager:
                    return self._json({"error": "Auto Train manager unavailable"}, 404)
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    from .autotrain_manager import MAX_UPLOAD_BYTES
                    if n <= 0 or n > MAX_UPLOAD_BYTES:
                        return self._json({"error": "Файл пустой или превышает лимит 512 МБ."}, 413)
                    metadata = {key: (values[0] if values else "") for key, values in q.items()}
                    filename = metadata.pop("filename", "")
                    result = manager.upload_stream(filename, self.rfile, n, metadata)
                    return self._json(result)
                except Exception as exc:  # noqa: BLE001
                    return self._json({"error": str(exc)}, 400)

            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json({"error": "bad json"}, 400)

            if u.path.startswith("/api/autotrain/"):
                if not manager:
                    return self._json({"error": "Auto Train manager unavailable"}, 404)
                try:
                    if u.path == "/api/autotrain/start":
                        syn = body.get("synthetic")
                        return self._json(manager.start(int(body.get("epochs", 80)), str(body.get("quality", "draft")),
                                                        None if syn in (None, "") else int(syn)))
                    if u.path == "/api/autotrain/remove":
                        return self._json(manager.remove_asset(str(body.get("asset_id", ""))))
                except Exception as exc:  # noqa: BLE001
                    return self._json({"error": str(exc)}, 400)
                return self._json({"error": "unknown Auto Train action"}, 404)

            ctl = c and c["ctl"]
            if not ctl:
                return self._json({"error": "this channel is read-only"}, 400)
            if u.path == "/api/control":
                ctl.control(str(body.get("cmd")), body.get("value"))
                return self._json({"ok": True})
            if u.path == "/api/probe":
                ok = ctl.request_probe(str(body.get("cat")), float(body.get("size", .75)), float(body.get("yaw", 0)), float(body.get("aspect", 1)))
                return self._json({"ok": ok})
            self._json({"error": "unknown"}, 404)

    return H


def serve(hub: Hub, host="127.0.0.1", port=8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(hub))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="http").start()
    return srv
