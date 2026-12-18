"""
Sunday-morning re-run, after inactives are announced
====================================================

    python gameday.py            # re-run the weekly pipeline with game-day statuses
    python gameday.py --push     # ...and push the refreshed projections to the web app

Run it about 11:45 ET (inactives for the 1:00 games are out at ~11:30), and
again around 3:00 ET for the late games if you like. It runs run_all.py with
FF_GAMEDAY=1, which swaps the Friday injury report for ESPN's live statuses:
late scratches are fully out (their teammates get the extra work) and
Questionable players who are active count in full. The slow steps (benchmark,
backtest) are skipped.
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--push", action="store_true", help="commit + push web/ffweb/data/projections.json")
    args, rest = parser.parse_known_args()
    env = dict(os.environ, FF_GAMEDAY="1", PYTHONIOENCODING="utf-8")
    code = subprocess.call([sys.executable, os.path.join(HERE, "run_all.py"), *rest], cwd=HERE, env=env)
    if code != 0:
        sys.exit(code)
    if args.push:
        data = os.path.join("web", "ffweb", "data", "projections.json")
        subprocess.check_call(["git", "add", data], cwd=HERE)
        if subprocess.call(["git", "diff", "--cached", "--quiet"], cwd=HERE) != 0:
            subprocess.check_call(["git", "commit", "-m", "Game-day projections (after inactives)"], cwd=HERE)
            subprocess.check_call(["git", "push"], cwd=HERE)
        print("pushed: the web app redeploys in a minute or two")


if __name__ == "__main__":
    main()
