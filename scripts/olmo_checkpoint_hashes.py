"""OLMo checkpoint identity (PREREGISTRATION.md, Amendment 6, A6.3): Hugging Face metadata only, no weights.

For each A4.6 (iii) revision of allenai/OLMo-1B-0724-hf: the commit sha (against
olmo_full.json where present), the date of the branch's latest commit, and per
file the size and the LFS sha256 (git blob id for non-LFS files). Then, for
each pair of revisions, which files are byte-identical by hash.

Output: results/exploratory/olmo_checkpoint_hashes.json (tracked).
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

from huggingface_hub import HfApi

from olmo_regime import REPO, REVISIONS

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "exploratory"


def file_ids(info):
    return {s.rfilename: dict(size=s.size, lfs_sha256=s.lfs.sha256 if s.lfs else None,
                              blob_id=None if s.lfs else s.blob_id) for s in info.siblings}


def same_files(a, b):
    """{file: True/False} for files present in both; identity by LFS sha256, else blob id."""
    key = lambda f: f["lfs_sha256"] or f["blob_id"]
    return {f: key(a[f]) == key(b[f]) for f in sorted(set(a) & set(b))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    full_path = args.out_dir / "olmo_full.json"
    recorded = json.loads(full_path.read_text()) if full_path.exists() else {}
    api, revs = HfApi(), {}
    for rev in REVISIONS:
        info = api.model_info(REPO, revision=rev, files_metadata=True)
        rec = recorded.get(rev, {}).get("sha")
        revs[rev] = dict(commit=info.sha, recorded_commit=rec,
                         commit_matches_record=None if rec is None else rec == info.sha,
                         last_commit=api.list_repo_commits(REPO, revision=rev)[0].created_at.isoformat(),
                         files=file_ids(info))
        print(f"{rev}: commit {info.sha[:10]} (recorded {rec[:10] if rec else '-'}), {revs[rev]['last_commit']}")
    pairs = {f"{a}|{b}": same_files(revs[a]["files"], revs[b]["files"]) for a, b in combinations(REVISIONS, 2)}
    out = args.out_dir / "olmo_checkpoint_hashes.json"
    out.write_text(json.dumps(dict(repo=REPO, revisions=revs, identical_files=pairs), indent=1))
    for pair, same in pairs.items():
        print(f"{pair}: identical {[f for f, s in same.items() if s]}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
