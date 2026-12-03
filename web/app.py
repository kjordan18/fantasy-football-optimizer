"""
Vercel entry point: one small WSGI app (no framework needed).

  POST /api/analyze  {league_url, espn_s2?, swid?, team_id?}
  POST /api/trade    {... same, plus team_a, team_b, a_sends, b_sends}
  GET  /             the page in public/ (Vercel's CDN normally serves these first)
"""

import json
import mimetypes
import os
import sys
import traceback

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(WEB_DIR, "public")
if WEB_DIR not in sys.path:
    sys.path.insert(0, WEB_DIR)

from ffweb import core  # noqa: E402

ROUTES = {"/api/analyze": core.analyze, "/api/trade": core.trade, "/api/meta": core.meta}
MAX_BODY = 64 * 1024


def _json(start_response, status, body):
    data = json.dumps(body, allow_nan=False).encode()
    start_response(status, [("Content-Type", "application/json"), ("Cache-Control", "no-store"),
                            ("Content-Length", str(len(data)))])
    return [data]


def _static(path, start_response):
    rel = "index.html" if path in ("", "/") else path.lstrip("/")
    full = os.path.realpath(os.path.join(PUBLIC_DIR, rel))
    if not full.startswith(os.path.realpath(PUBLIC_DIR) + os.sep) or not os.path.isfile(full):
        start_response("404 Not Found", [("Content-Type", "text/plain")])
        return [b"Not found"]
    with open(full, "rb") as fh:
        data = fh.read()
    ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
    start_response("200 OK", [("Content-Type", ctype), ("Content-Length", str(len(data)))])
    return [data]


def app(environ, start_response):
    path = environ.get("PATH_INFO", "/")
    action = ROUTES.get(path.rstrip("/"))
    if action is None:
        if environ.get("REQUEST_METHOD") in ("GET", "HEAD"):
            return _static(path, start_response)
        start_response("404 Not Found", [("Content-Type", "text/plain")])
        return [b"Not found"]
    if environ.get("REQUEST_METHOD") != "POST":
        return _json(start_response, "405 Method Not Allowed", {"error": "Use POST."})
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
        if length > MAX_BODY:
            raise core.UserError("Request too large.")
        payload = json.loads(environ["wsgi.input"].read(length) or b"{}")
        return _json(start_response, "200 OK", action(payload))
    except core.UserError as exc:
        return _json(start_response, "400 Bad Request", {"error": str(exc)})
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()   # never log the request body: it can hold cookies
        return _json(start_response, "500 Internal Server Error",
                     {"error": f"Something went wrong on our side ({type(exc).__name__})."})


application = app
