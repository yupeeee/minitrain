"""Host the offline dashboard and its read-only log endpoints."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from contextlib import suppress
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from socket import socket
from urllib.parse import parse_qs, urlsplit

from .logs import discover_runs, read_events


class ViewerHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        request: socket,
        client_address: tuple[str, int],
        server: ThreadingHTTPServer,
        *,
        root: Path,
        page: bytes,
    ) -> None:
        self.root = root
        self.page = page
        super().__init__(request, client_address, server)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        pass

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        with suppress(BrokenPipeError, ConnectionResetError):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

    def _json(self, payload: object, status: int = 200) -> None:
        self._send(status, "application/json", json.dumps(payload).encode("utf-8"))

    def do_GET(self) -> None:
        host = self.headers.get("Host", "")
        if not re.fullmatch(
            r"(?:127\.0\.0\.1|localhost\.?|\[::1\])(?::[0-9]{1,5})?",
            host,
            re.IGNORECASE,
        ):
            self._json(
                {
                    "error": "Open the loopback URL or the local address from your SSH port forward"
                },
                403,
            )
            return
        try:
            url = urlsplit(self.path)
            if url.path == "/":
                self._send(200, "text/html; charset=utf-8", self.page)
            elif url.path == "/api/runs":
                self._json({"runs": discover_runs(self.root)})
            elif url.path == "/api/events":
                query = parse_qs(url.query, max_num_fields=3)
                run = query.get("run", [""])[0]
                offset = int(query.get("offset", ["0"])[0])
                identity = query.get("identity", [""])[0]
                self._json(read_events(self.root, run, offset, identity))
            else:
                self._json({"error": "Not found"}, 404)
        except OSError:
            self._json({"error": "Run log is unavailable"}, 404)
        except ValueError as error:
            self._json({"error": str(error)}, 400)


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="minitrain logs", description="View training logs in a local dashboard."
    )
    parser.add_argument("logs_folder", type=Path)
    parser.add_argument(
        "--port", type=int, default=6006, help="HTTP port (default: 6006)"
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        return error.code
    try:
        root = args.logs_folder.expanduser().resolve()
        if not root.is_dir():
            raise ValueError(
                f"Log directory does not exist or is not a directory: {root}"
            )
        if not 0 <= args.port <= 65535:
            raise ValueError("Port must be between 0 and 65535")
        page = files(__package__).joinpath("index.html").read_bytes()
        with ThreadingHTTPServer(
            ("127.0.0.1", args.port), partial(ViewerHandler, root=root, page=page)
        ) as server:
            host, port = server.server_address
            print(f"http://{host}:{port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError) as error:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        return 2
    return 0
