"""Shared request handling for the Vercel functions and the local dev server."""

import json
import traceback

from ffweb import core

MAX_BODY = 64 * 1024


def handle(handler, action):
    """Read a JSON body from a BaseHTTPRequestHandler, run `action`, write JSON back."""
    try:
        length = int(handler.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise core.UserError("Request too large.")
        payload = json.loads(handler.rfile.read(length) or b"{}")
        status, body = 200, action(payload)
    except core.UserError as exc:
        status, body = 400, {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        # Never echo the request (it can hold cookies); log only the traceback.
        traceback.print_exc()
        status, body = 500, {"error": f"Something went wrong on our side ({type(exc).__name__})."}
    data = json.dumps(body, allow_nan=False).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)
