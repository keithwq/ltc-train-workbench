"""Launch the local MI1602 Train Workbench Web UI at http://127.0.0.1:8769."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

from aiohttp import web

_WB_ROOT = Path(__file__).resolve().parents[1]
_WB_SRC = _WB_ROOT / "src"
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.workbench_server import create_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start MI1602 Train Workbench Web Server (:8769).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8769, help="HTTP port (default 8769)")
    parser.add_argument("--open-browser", action="store_true", help="Open default browser after startup")
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}/"
    print(f"[workbench] Starting MI1602 Train Workbench at {url}")
    if args.open_browser:
        webbrowser.open(url)
    app = create_app()
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
