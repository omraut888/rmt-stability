"""Stream checkpoints one at a time: check free disk, download, analyse, delete.

Files go to their own folder under STREAM_ROOT (default ~/.cache/rmt-stream,
override with RMT_STREAM_DIR), not into the Hugging Face cache, so deleting the
folder frees the space. Before each download the free space on that disk must
exceed the download by MARGIN_GB; otherwise DiskSpaceError and nothing is fetched.
A folder left by an interrupted run is deleted and fetched again.
"""
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

STREAM_ROOT = Path(os.environ.get("RMT_STREAM_DIR", Path.home() / ".cache" / "rmt-stream"))
MARGIN_GB = 10


class DiskSpaceError(RuntimeError):
    pass


def plan(repo, rev, wanted):
    """(commit sha, [(file, bytes)]) for the files of `wanted` (names or a predicate) at this revision."""
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    keep = wanted if callable(wanted) else (lambda f: f in wanted)
    files = [(s.rfilename, s.size or 0) for s in info.siblings if keep(s.rfilename)]
    if not callable(wanted) and len(files) != len(wanted):
        raise FileNotFoundError(f"{repo}@{rev}: missing {sorted(set(wanted) - {f for f, _ in files})}")
    return info.sha, files


def free_bytes():
    STREAM_ROOT.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(STREAM_ROOT).free


def ensure_space(nbytes):
    free = free_bytes()
    if free - nbytes < MARGIN_GB * 1e9:
        raise DiskSpaceError(f"{free / 1e9:.1f} GB free at {STREAM_ROOT}; need {nbytes / 1e9:.2f} GB plus a "
                             f"{MARGIN_GB} GB margin; nothing downloaded")
    return free


@contextmanager
def streamed(repo, rev, wanted):
    """Download the files to a fresh folder, yield (folder, info), delete the folder afterwards."""
    folder = STREAM_ROOT / repo.replace("/", "--") / rev
    if folder.exists():
        shutil.rmtree(folder)
    sha, files = plan(repo, rev, wanted)
    total = sum(s for _, s in files)
    free = ensure_space(total)
    t0 = time.time()
    try:
        for f, _ in files:
            hf_hub_download(repo, f, revision=sha, local_dir=folder)
        info = dict(repo=repo, revision=rev, sha=sha, files=[f for f, _ in files], bytes=total,
                    free_before_gb=round(free / 1e9, 1), download_s=round(time.time() - t0, 1))
        yield folder, info
    finally:
        shutil.rmtree(folder, ignore_errors=True)
