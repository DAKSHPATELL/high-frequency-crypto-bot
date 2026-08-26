#!/usr/bin/env python3
"""Local stand-in for the Vercel runtime.

Serves `public/` as static files and routes `/api/<name>` through the same
`quantlab.web.dispatch` the serverless functions use, so what runs here is what
runs deployed.

    python scripts/dev_server.py            # http://127.0.0.1:8000
    python scripts/dev_server.py --port 3000
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.web import dispatch  # noqa: E402


class DevHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "public"), **kwargs)

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/api/"):
            return self._api()
        return super().do_GET()

    def _api(self):
        name = self.path.split("?", 1)[0].removeprefix("/api/").strip("/")
        status, body = dispatch(name, self.path)
        encoded = json.dumps(body, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"  {self.address_string()} {fmt % args}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), partial(DevHandler))
    print(f"quantlab dev server -> http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
