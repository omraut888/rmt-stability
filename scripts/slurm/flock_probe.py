"""Probe run_h5's lock (fcntl.flock on <dir>/.lock) for scripts/slurm/flock_test.sbatch.

  import           import run_h5 (and through it torch) and exit: the warm-up step
  hold DIR READY   take the lock, write READY (json: pid, host, import_s), then sleep
                   until killed
  try DIR          try once: print REFUSED and exit 3 if another process holds it, or
                   print ACQUIRED and the stale holder it took over (if any), exit 0
Uses run_h5.acquire_lock itself, so the test covers the code that guards H5 runs.
Every mode prints how long the run_h5 import took, so slow starts on a cold node
show up in the log.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

T0 = time.monotonic()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_h5 import RunLocked, acquire_lock  # noqa: E402

IMPORT_S = round(time.monotonic() - T0, 1)


def main():
    mode = sys.argv[1]
    print(f"run_h5 import took {IMPORT_S} s", file=sys.stderr, flush=True)
    if mode == "import":
        return
    folder = Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "hold":
        _fh, stale = acquire_lock(folder)
        ready = Path(sys.argv[3])
        tmp = ready.with_name(ready.name + ".tmp")  # atomic, so a reader never sees half a file
        tmp.write_text(json.dumps(dict(pid=os.getpid(), host=socket.gethostname(), stale=stale,
                                       import_s=IMPORT_S)))
        os.replace(tmp, ready)
        print(f"HOLDING {folder} pid {os.getpid()} host {socket.gethostname()}", flush=True)
        while True:
            time.sleep(60)
    if mode != "try":
        sys.exit(f"unknown mode {mode}")
    try:
        _fh, stale = acquire_lock(folder)
    except RunLocked as e:
        print(f"REFUSED {e}", flush=True)
        sys.exit(3)
    print(f"ACQUIRED stale={stale}", flush=True)


if __name__ == "__main__":
    main()
