"""
Run the web app locally:   python web/dev_server.py   then open http://localhost:8000

Serves the static page and the two API endpoints with the same code Vercel runs.
Add --use-my-login to test your own private league without pasting cookies into the page.
"""

import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WEB_DIR)

from ffweb import core  # noqa: E402
from ffweb.handler import handle  # noqa: E402

ROUTES = {"/api/analyze": core.analyze, "/api/trade": core.trade}


def with_local_login(action):
    """--use-my-login: fill in ESPN cookies from your .env when the form leaves them blank (local testing only)."""
    sys.path.insert(0, os.path.dirname(WEB_DIR))
    import env_config

    def run(payload):
        if not payload.get("espn_s2") and not payload.get("swid"):
            payload = {**payload, "espn_s2": env_config.ESPN_S2, "swid": env_config.ESPN_SWID}
        return action(payload)
    return run


class DevHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        action = ROUTES.get(self.path.split("?")[0])
        if action is None:
            self.send_error(404)
            return
        handle(self, action)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s\n" % (fmt % args))


if __name__ == "__main__":
    if "--use-my-login" in sys.argv:
        ROUTES = {path: with_local_login(fn) for path, fn in ROUTES.items()}
        print("Using the ESPN cookies from .env when the form leaves them blank")
    port = int(os.environ.get("PORT", 8000))
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(DevHandler, directory=WEB_DIR))
    print(f"Serving on http://localhost:{port}")
    server.serve_forever()
