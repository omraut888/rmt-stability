"""Download Pythia checkpoints into the Hugging Face cache.

--model picks the size (70m, 160m, 410m; default 160m, repo EleutherAI/pythia-<size>).
Download only: no model is loaded and no weights are read.

Before any download, the free space on the cache's disk is checked; under
15 GB the script stops with a message and downloads nothing.

Per revision, fetches config.json and the weights file (model.safetensors if
the revision has one, otherwise pytorch_model.bin). Files already in the cache
are skipped; a failed revision is reported and the next one is tried.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, constants, hf_hub_download, try_to_load_from_cache

MIN_FREE_GB = 15
REVISIONS = ["step0", "step1000", "step8000", "step36000", "step72000", "step143000"]
WEIGHT_FILES = ["model.safetensors", "pytorch_model.bin"]  # in order of preference


def plan(api, repo, revision):
    """[(filename, size_bytes)] to fetch for this revision, from repo metadata."""
    info = api.model_info(repo, revision=revision, files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    weights = next((f for f in WEIGHT_FILES if f in sizes), None)
    if weights is None:
        raise RuntimeError(f"no weights file among {WEIGHT_FILES}")
    return [(f, sizes[f]) for f in ("config.json", weights)]


def fetch(api, repo, revision):
    files = plan(api, repo, revision)
    total = sum(s or 0 for _, s in files)
    print(f"{revision}: {', '.join(f for f, _ in files)} | {total / 1e6:.1f} MB", flush=True)
    status = "cached"
    for f, _ in files:
        if isinstance(try_to_load_from_cache(repo, f, revision=revision), str):
            print(f"  {f}: already cached", flush=True)
            continue
        hf_hub_download(repo, f, revision=revision)
        status = "downloaded"
        print(f"  {f}: downloaded", flush=True)
    return status, total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="160m", help="Pythia size, e.g. 70m, 160m, 410m (default 160m)")
    p.add_argument("--revisions", nargs="+", default=REVISIONS)
    p.add_argument("--dry-run", action="store_true", help="print the revision list, no network access")
    args = p.parse_args()
    repo = f"EleutherAI/pythia-{args.model}"

    print(f"repo {repo}, revisions {args.revisions}")
    if args.dry_run:
        return
    cache = Path(constants.HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(cache).free / 1e9
    print(f"free space at {cache}: {free_gb:.1f} GB")
    if free_gb < MIN_FREE_GB:
        print(f"stopping: under {MIN_FREE_GB} GB free, nothing downloaded")
        sys.exit(2)
    api = HfApi()
    t0 = time.time()
    rows = []
    for rev in args.revisions:
        tr = time.time()
        try:
            status, size = fetch(api, repo, rev)
        except Exception as e:  # keep going: one bad revision must not stop the rest
            status, size = f"FAILED: {type(e).__name__}: {e}", None
            print(f"{rev}: {status}", flush=True)
        rows.append((rev, status, size, time.time() - tr))

    print("\nsummary")
    print(f"{'revision':<11} {'size MB':>8} {'time s':>7}  status")
    for rev, status, size, dt in rows:
        print(f"{rev:<11} {'-' if size is None else f'{size / 1e6:.1f}':>8} {dt:7.1f}  {status}")
    print(f"\ntotal runtime {time.time() - t0:.1f}s")
    sys.exit(1 if any(r[1].startswith("FAILED") for r in rows) else 0)


if __name__ == "__main__":
    main()
