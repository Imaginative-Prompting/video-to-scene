"""Localhost-only (127.0.0.1) static HTTP server for `v2s serve <project> [--port 7441]`."""
from __future__ import annotations

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _ViewerHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".ply": "application/octet-stream",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Quiet unless verbose
        return


def resolve_app_dir(project_or_app: str | Path) -> Path:
    """Resolve either an already-packaged app directory (with index.html) or a v2s project root."""
    p = Path(project_or_app).resolve()
    if (p / "index.html").is_file():
        return p
    s8 = p / "work" / "08-app"
    if s8.is_dir():
        for sub in sorted(s8.iterdir()):
            if sub.is_dir() and (sub / "index.html").is_file():
                return sub
    raise FileNotFoundError(f"No built stage-8 app (index.html) found under {p}; run `v2s run <project> --from 8 --to 8` first")


def serve_directory(app_dir: str | Path, port: int = 7441, *, quiet: bool = False) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound strictly to 127.0.0.1."""
    root = Path(app_dir).resolve()
    handler = functools.partial(_ViewerHandler, directory=str(root))
    httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), handler)
    if not quiet:
        actual_port = httpd.server_address[1]
        print(f"Serving {root} at http://127.0.0.1:{actual_port}/ (Ctrl+C to stop)")
    return httpd


def run_server(project_or_app: str | Path, port: int = 7441) -> int:
    app_dir = resolve_app_dir(project_or_app)
    httpd = serve_directory(app_dir, port=port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0
