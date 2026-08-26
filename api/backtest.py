"""Vercel serverless function: /api/backtest

Transport only -- routing, validation and payload shaping live in
`quantlab.web`, where they are covered by the test suite.
"""
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantlab.web import serve  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802  (name fixed by BaseHTTPRequestHandler)
        serve(self, "backtest")

    def log_message(self, *args):
        """Silence per-request stderr logging in the function runtime."""
