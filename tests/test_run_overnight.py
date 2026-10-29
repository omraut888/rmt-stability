"""run_overnight.sh's single-runner lock, on a copy of the script whose steps are dummies."""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DUMMY = "import os, time; time.sleep(float(os.environ.get('DUMMY_SLEEP', '0')))\n"


def steps():
    """(label, script) of the active STEPS entries of run_overnight.sh."""
    text = (ROOT / "scripts" / "run_overnight.sh").read_text()
    block = re.search(r"^STEPS=\((.*?)^\)", text, re.S | re.M).group(1)
    entries = re.findall(r'"([^"]+)"', block) or block.split()
    return [(e.split(":")[0], e.split(":", 1)[-1].split()[0]) for e in entries]


@pytest.fixture
def repo(tmp_path):
    """tmp_path/scripts/run_overnight.sh, with every step script replaced by a sleep."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "run_overnight.sh", tmp_path / "scripts")
    for _, script in steps():
        (tmp_path / "scripts" / f"{script}.py").write_text(DUMMY)
    return tmp_path


def start(repo, sleep):
    env = dict(os.environ, PYTHON=sys.executable, DUMMY_SLEEP=str(sleep))
    return subprocess.Popen(["bash", str(repo / "scripts" / "run_overnight.sh")], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def lock(repo):
    return repo / "results" / "overnight" / ".lock"


def wait_for(cond, timeout=20):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        time.sleep(0.05)


def test_second_runner_refuses_without_touching_logs(repo):
    first = start(repo, 3)
    try:
        log = repo / "results" / "overnight" / f"{steps()[0][0]}.log"
        wait_for(log.exists)
        before = log.read_text()
        second = start(repo, 0)
        _, err = second.communicate(timeout=20)
        assert second.returncode == 1 and f"pid {first.pid}" in err and "refusing to start" in err
        assert log.read_text().startswith(before)  # not truncated by the second runner
        assert os.readlink(lock(repo)) == str(first.pid)
    finally:
        first.communicate(timeout=60)
    assert first.returncode == 0 and not os.path.lexists(lock(repo))  # released on exit


def test_stale_lock_is_taken_over(repo):
    dead = subprocess.Popen(["true"])
    dead.wait()
    other = os.getpid()  # alive, but not a run_overnight.sh: a reused pid
    for pid in (dead.pid, other):
        lock(repo).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(str(pid), lock(repo))
        r = start(repo, 0)
        _, err = r.communicate(timeout=60)
        assert r.returncode == 0 and "stale lock" in err and f"pid {pid} is not running" in err
        assert not os.path.lexists(lock(repo))
        assert steps()[-1][0] in (repo / "results" / "overnight" / "SUMMARY.txt").read_text()
