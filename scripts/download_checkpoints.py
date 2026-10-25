"""Download Pythia-160M checkpoints into the Hugging Face cache.

Download only: no model is loaded and no weights are read. Real-model analysis
waits for the pre-registration amendment.

Per revision, fetches config.json and the weights file (model.safetensors if
the revision has one, otherwise pytorch_model.bin). Files already in the cache
are skipped; a failed revision is reported and the next one is tried.
"""
import argparse
import sys
import time

from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

REPO = "EleutherAI/pythia-160m"
REVISIONS = ["step0", "step1000", "step8000", "step36000", "step72000", "step143000"]
WEIGHT_FILES = ["model.safetensors", "pytorch_model.bin"]  # in order of preference


def plan(api, revision):
    """[(filename, size_bytes)] to fetch for this revision, from repo metadata."""
    info = api.model_info(REPO, revision=revision, files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    weights = next((f for f in WEIGHT_FILES if f in sizes), None)
    if weights is None:
        raise RuntimeError(f"no weights file among {WEIGHT_FILES}")
    return [(f, sizes[f]) for f in ("config.json", weights)]


def fetch(api, revision):
    files = plan(api, revision)
    total = sum(s or 0 for _, s in files)
    print(f"{revision}: {', '.join(f for f, _ in files)} | {total / 1e6:.1f} MB", flush=True)
    status = "cached"
    for f, _ in files:
        if isinstance(try_to_load_from_cache(REPO, f, revision=revision), str):
            print(f"  {f}: already cached", flush=True)
            continue
        hf_hub_download(REPO, f, revision=revision)
        status = "downloaded"
        print(f"  {f}: downloaded", flush=True)
    return status, total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--revisions", nargs="+", default=REVISIONS)
    p.add_argument("--dry-run", action="store_true", help="print the revision list, no network access")
    args = p.parse_args()

    print(f"repo {REPO}, revisions {args.revisions}")
    if args.dry_run:
        return
    api = HfApi()
    t0 = time.time()
    rows = []
    for rev in args.revisions:
        tr = time.time()
        try:
            status, size = fetch(api, rev)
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
