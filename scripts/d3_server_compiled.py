"""Serve a d3 package like its own d3_server.py, with the language layers compiled by torch.compile.

Usage: .venv-d3/bin/python scripts/d3_server_compiled.py [--model models/d3-mini] [--hold 4] [--port 8000]

Start it through scripts/serve_d3.sh. The language layers run about 12% faster compiled, and answers
move by at most about 0.004 in probability. The model package stays unedited, because its load check
hashes its files.

Warm-up sends two requests with the shape that src/d3_policy.py sends for the given --hold, so the
compile runs before the server accepts requests. A request with another shape compiles again on its
first call.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.d3_policy import D3Policy  # noqa: E402


def load_package(model_dir: str) -> tuple[ModuleType, ModuleType]:
    """Import d3_runtime and d3_server from the package directory, so each model runs its own runtime code."""
    sys.path.insert(0, str(Path(model_dir).resolve()))
    return importlib.import_module("d3_runtime"), importlib.import_module("d3_server")


def warm_up(model: Any, hold: int) -> None:
    """Run two requests shaped like D3Policy(hold=hold) requests, and print how long each took."""
    policy = D3Policy(hold=hold)
    width, height = policy.image_size
    images = policy.observe(np.zeros((height, width, 3), dtype=np.uint8))
    for label in ("compile", "check"):
        start = time.perf_counter()
        model.system_one(state=policy.state, questions=policy.questions, images=images)
        model.synchronize()
        print(f"warm-up {label}: {time.perf_counter() - start:.1f} s", flush=True)


def main() -> None:
    """Load the model, compile its language layers, warm up, and serve System One over HTTP."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(ROOT / "models" / "d3-mini"), help="d3 package directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hold", type=int, default=4, help="the --d3-hold that test.py will use")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    runtime, server_module = load_package(args.model)
    model = runtime.D3.from_pretrained(args.model, device=args.device)
    # Every request from one test.py run has the same shape. dynamic=False compiles each new shape
    # separately in place of a slower graph for variable shapes.
    model.encoder = torch.compile(model.encoder, dynamic=False)
    warm_up(model, args.hold)

    api_key = os.environ.get(server_module.KEY_VARIABLE) or None
    server = server_module.serve(model, args.host, args.port, api_key=api_key)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}{server_module.SYSTEM_ONE_PATH}"
    print(f"d3 System One server (compiled): {model.model_name} on {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
