"""Serve one page in the browser and wait for the person to submit it.

The app asks its questions on local pages: where each photo was taken, how
many pictures a file holds, where the tank's limits are. Each page posts its
answer back as JSON to this tiny server, which runs only on this computer.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable


def serve_form(
    page: str,
    parse: Callable[[Any], Any],
    port: int = 0,
    open_browser: bool = True,
    on_ready: Callable[[str], None] | None = None,
    max_bytes: int = 2_000_000,
) -> Any:
    """Serve `page`, wait for a POST to /submit, and return `parse(posted JSON)`.

    `parse` checks the answer and raises ValueError, KeyError or TypeError if
    it is unusable. The page then gets a 400 reply and can try again. Blocks
    until a good answer arrives. Ctrl+C cancels.
    """
    body = page.encode("utf-8")
    box: dict[str, Any] = {}
    submitted = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        def _send(self, code: int, data: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.split("?")[0] in ("/", "/index.html"):
                self._send(200, body, "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/submit":
                self._send(404, b"not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > max_bytes:
                    raise ValueError("request too large")
                answer = parse(json.loads(self.rfile.read(length)))
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, str(exc).encode(), "text/plain")
                return
            box["answer"] = answer
            self._send(200, b'{"ok": true}', "application/json")
            submitted.set()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        if on_ready:
            on_ready(url)
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:  # no browser on this machine: the printed address still works
                pass
        while not submitted.wait(0.25):
            pass
    finally:
        server.shutdown()
        server.server_close()
    return box["answer"]
