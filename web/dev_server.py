"""
Run the web app locally:   python web/dev_server.py   then open http://localhost:8000

Runs the same WSGI app Vercel runs (web/app.py).
Add --use-my-login to test your own private league without pasting cookies into the page:
blank cookie fields are filled from your .env (local testing only).
"""

import os
import sys
from wsgiref.simple_server import make_server

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WEB_DIR)

import app as web_app  # noqa: E402

if __name__ == "__main__":
    if "--use-my-login" in sys.argv:
        sys.path.insert(0, os.path.dirname(WEB_DIR))
        import env_config

        def with_login(action):
            def run(payload):
                if not payload.get("espn_s2") and not payload.get("swid"):
                    payload = {**payload, "espn_s2": env_config.ESPN_S2, "swid": env_config.ESPN_SWID}
                return action(payload)
            return run
        web_app.ROUTES = {path: with_login(fn) for path, fn in web_app.ROUTES.items()}
        print("Using the ESPN cookies from .env when the form leaves them blank")
    port = int(os.environ.get("PORT", 8000))
    print(f"Serving on http://localhost:{port}")
    make_server("127.0.0.1", port, web_app.app).serve_forever()
