"""Copy completed local recovery checkpoints to persistent storage.

The source writer uses atomic rename, so an already-open source is a stable
snapshot even while the next checkpoint is being written. Keep the prior
destination until the new copy has finished and its checksum is verified.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import signal
import time
import uuid


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mirror(source: Path, destination: Path) -> tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        h = hashlib.sha256()
        with source.open("rb") as src, temporary.open("xb") as dst:
            stat = os.fstat(src.fileno())
            for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                dst.write(block)
                h.update(block)
            dst.flush()
            os.fsync(dst.fileno())
        if temporary.stat().st_size != stat.st_size or digest(temporary) != h.hexdigest():
            raise IOError("checkpoint copy verification failed")
        os.replace(temporary, destination)
        return stat.st_mtime_ns, stat.st_size
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=20)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    stop_requested = False
    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    last = None
    while True:
        if args.source.exists():
            stat = args.source.stat()
            current = (stat.st_mtime_ns, stat.st_size)
            if current != last:
                try:
                    last = mirror(args.source, args.destination)
                    print(f"Mirrored verified checkpoint ({last[1]} bytes)", flush=True)
                except OSError as exc:
                    print(f"Checkpoint mirror failed: {exc}", flush=True)
                    if args.once:
                        raise
        elif args.once:
            raise FileNotFoundError(args.source)
        if args.once or stop_requested:
            return
        for _ in range(args.interval):
            if stop_requested:
                return
            time.sleep(1)


if __name__ == "__main__":
    main()
