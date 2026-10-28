"""run_h5's run-folder lock and process-unique temp files; no model or eval data."""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_h5  # noqa: E402

ENV = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "scripts"), str(ROOT / "src")]))
HOLD = """
import sys, time
from pathlib import Path
import run_h5
run_h5.acquire_lock(Path(sys.argv[1]))
print("locked", flush=True)
time.sleep(60)
"""


def hold_lock(out):
    """A child process holding out/.lock; returns once it holds it."""
    p = subprocess.Popen([sys.executable, "-c", HOLD, str(out)], env=ENV, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "locked"
    return p


def test_second_holder_is_refused_and_named(tmp_path):
    p = hold_lock(tmp_path)
    try:
        with pytest.raises(run_h5.RunLocked, match=f'"pid": {p.pid}'):
            run_h5.acquire_lock(tmp_path)
    finally:
        p.kill()
        p.wait()


def test_lock_of_killed_holder_is_stale_and_taken_over(tmp_path):
    p = hold_lock(tmp_path)
    p.send_signal(signal.SIGKILL)  # no cleanup: the lock file still names it
    p.wait()
    assert json.loads((tmp_path / ".lock").read_text())["pid"] == p.pid
    fh, stale = run_h5.acquire_lock(tmp_path)
    assert json.loads(stale)["pid"] == p.pid
    assert json.loads((tmp_path / ".lock").read_text())["pid"] == os.getpid()
    fh.close()


def test_clean_exit_frees_the_lock(tmp_path):
    subprocess.run([sys.executable, "-c", "import sys, run_h5; from pathlib import Path;"
                    " run_h5.acquire_lock(Path(sys.argv[1]))", str(tmp_path)], env=ENV, check=True)
    assert (tmp_path / ".lock").read_text() == ""
    fh, stale = run_h5.acquire_lock(tmp_path)
    assert stale is None
    fh.close()


def test_run_h5_refuses_a_locked_folder_before_loading_anything(tmp_path):
    out = tmp_path / "70m" / "step0"
    out.mkdir(parents=True)
    p = hold_lock(out)
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_h5.py"), "--model", "70m",
                            "--checkpoint", "step0", "--out", str(tmp_path)], env=ENV, capture_output=True,
                           text=True, timeout=120)
    finally:
        p.kill()
        p.wait()
    assert r.returncode != 0 and "refusing to start" in r.stderr
    assert sorted(f.name for f in out.iterdir()) == [".lock"]  # no manifest or logs touched


def test_temp_name_is_unique_to_the_process(tmp_path, monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(run_h5.os, "replace", lambda a, b: (seen.append(Path(a).name), real(a, b)))
    run_h5.save_atomic(tmp_path / "x.npy", np.zeros(3))
    assert f".{os.getpid()}.tmp.npy" in seen[0]


def test_concurrent_writers_to_one_file_do_not_collide(tmp_path):
    """The failure of 2026-10-28: two processes saving the same file through one shared temp name."""
    code = ("import sys, numpy as np, run_h5; from pathlib import Path\n"
            "for _ in range(300): run_h5.save_atomic(Path(sys.argv[1]), np.arange(200.0))")
    ps = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "u" / "f.npy")], env=ENV,
                           stderr=subprocess.PIPE, text=True) for _ in range(4)]
    errs = [p.communicate()[1] for p in ps]
    assert all(p.returncode == 0 for p in ps), errs
    assert np.array_equal(np.load(tmp_path / "u" / "f.npy"), np.arange(200.0))
    assert sorted(f.name for f in (tmp_path / "u").iterdir()) == ["f.npy"]
