"""POST /api/analyze  {league_url, espn_s2?, swid?, team_id?} -> lineup, waivers, rankings, trade ideas."""

import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ffweb import core  # noqa: E402
from ffweb.handler import handle  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        handle(self, core.analyze)
