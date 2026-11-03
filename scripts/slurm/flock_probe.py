"""Probe run_h5's lock (fcntl.flock on <dir>/.lock) for scripts/slurm/flock_test.sbatch.

  hold DIR READY   take the lock, write READY (json: pid, host), then sleep until killed
  try DIR          try once: print REFUSED and exit 3 if another process holds it, or
                   print ACQUIRED and the stale holder it took over (if any), exit 0
Uses run_h5.acquire_lock itself, so the test covers the code that guards H5 runs.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_h5 import RunLocked, acquire_lock  # noqa: E402


def main():
    mode, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "hold":
        _fh, stale = acquire_lock(folder)
        Path(sys.argv[3]).write_text(json.dumps(dict(pid=os.getpid(), host=socket.gethostname(), stale=stale)))
        print(f"HOLDING {folder} pid {os.getpid()} host {socket.gethostname()}", flush=True)
        while True:
            time.sleep(60)
    try:
        _fh, stale = acquire_lock(folder)
    except RunLocked as e:
        print(f"REFUSED {e}", flush=True)
        sys.exit(3)
    print(f"ACQUIRED stale={stale}", flush=True)


if __name__ == "__main__":
    main()
