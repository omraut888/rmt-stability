"""Record, after the fact, the Hugging Face commits that Stage 1 read for Pythia-70M, 160M and 410M.

Stage 1 (Amendments 1 to 4) read EleutherAI/pythia-{70m,160m,410m} from the local Hugging
Face cache but did not write the resolved commit SHAs into any committed record. This script
reads them from the cache (refs/<branch> -> commit; snapshots/<commit>/<file> -> blob) and
writes results/stage1/hf_meta_stage1.json. For LFS files the blob name is the file's SHA-256.

The record is made on 2026-11-14, after the analyses: it shows what the cache holds now. A ref
that had been re-fetched since Stage 1 would show the later commit; the snapshot timestamps are
recorded so this can be judged. Nothing is downloaded and no weight is read.

Refuses to overwrite an existing record.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage1" / "hf_meta_stage1.json"
CACHE = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
MODELS = ["70m", "160m", "410m"]
REVS = ["step0", "step1000", "step8000", "step36000", "step72000", "step143000"]


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def record(model, cache=CACHE):
    repo_dir = cache / f"models--EleutherAI--pythia-{model}"
    out = {}
    for rev in REVS:
        ref = repo_dir / "refs" / rev
        if not ref.exists():
            out[rev] = None
            continue
        commit = ref.read_text().strip()
        snap = repo_dir / "snapshots" / commit
        files = {}
        for f in sorted(snap.iterdir()) if snap.exists() else []:
            blob = f.resolve()
            files[f.name] = dict(blob=blob.name, size=blob.stat().st_size,
                                 sha256=blob.name if len(blob.name) == 64 else None)
        out[rev] = dict(commit=commit, ref_mtime=iso(ref.stat().st_mtime),
                        snapshot_mtime=iso(snap.stat().st_mtime) if snap.exists() else None, files=files)
    return {f"EleutherAI/pythia-{model}": out}


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    res = dict(note=("Recorded after the fact on 2026-11-14 from the local Hugging Face cache (refs and "
                     "snapshots). Stage 1 read these repositories through the same cache but did not record "
                     "the commits at the time. For LFS files the blob name is the SHA-256 of the file."),
               recorded=datetime.now(timezone.utc).isoformat(timespec="seconds"), cache=str(CACHE), repos={})
    for m in MODELS:
        res["repos"].update(record(m))
    OUT.write_text(json.dumps(res, indent=1))
    for repo, revs in res["repos"].items():
        print(repo, {r: (v["commit"][:10] if v else None) for r, v in revs.items()})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
