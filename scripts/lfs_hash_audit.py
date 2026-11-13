"""A9.10.1 hash audit of one Hub repository: Hugging Face metadata only, no weight bytes.

For every branch, the head commit and the size and LFS sha256 of every .bin and
.safetensors file (HfApi.model_info(files_metadata=True) at the head commit).
Uniqueness under A9.10.2 is over all branches, `main` excluded. The Pythia audit in
results/extension/lfs_hash_audit.json was made this way (A9.10.1); this script
makes the same record for another repository, e.g. allenai/OLMo-1B-0724-hf, which
A9.10.2 also covers ("every remaining read").

Rate limits: unauthenticated Hub API calls are limited, so a 429 waits 60 s and
retries, and progress is saved after every branch to <out>.partial; a rerun
continues from it. Output (--out, refuses to overwrite):
  {amendment, retrieved, method, branches: {repo: {branch: {commit, files}}}, shared_hashes: {repo: {sha: [branches]}}}
"""
import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

WEIGHTS = (".bin", ".safetensors")


def shared_hashes(branches):
    """{sha256: sorted branches} for hashes carried by more than one branch other than `main`."""
    occ = {}
    for br, v in branches.items():
        for m in v["files"].values():
            occ.setdefault(m["sha256"], set()).add(br)
    return {h: sorted(b) for h, b in occ.items() if len(b - {"main"}) > 1}


def call(f, *a, wait=60, tries=60, **k):
    from huggingface_hub.errors import HfHubHTTPError
    for _ in range(tries):
        try:
            return f(*a, **k)
        except HfHubHTTPError as e:
            if "429" not in str(e):
                raise
            time.sleep(wait)
    raise RuntimeError("rate limit: gave up")


def audit(repo, partial_path, log=print):
    from huggingface_hub import HfApi
    api = HfApi()
    done = json.loads(Path(partial_path).read_text()) if Path(partial_path).exists() else {}
    refs = call(api.list_repo_refs, repo).branches
    for j, b in enumerate(refs):
        if b.name in done and done[b.name]["commit"] == b.target_commit:
            continue
        info = call(api.model_info, repo, revision=b.target_commit, files_metadata=True)
        done[b.name] = dict(commit=b.target_commit, files={
            s.rfilename: dict(size=s.size, sha256=s.lfs.sha256 if s.lfs else None)
            for s in info.siblings if s.rfilename.endswith(WEIGHTS)})
        Path(partial_path).write_text(json.dumps(done))
        if j % 50 == 0:
            log(f"{repo}: {len(done)}/{len(refs)} branches")
        time.sleep(0.4)
    names = {b.name for b in refs}
    return {k: done[k] for k in sorted(done) if k in names}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    partial = Path(str(args.out) + ".partial")
    branches = audit(args.repo, partial)
    rec = dict(amendment="A9.10.1 method", retrieved=date.today().isoformat(),
               method=("Hugging Face Hub API metadata only: for every branch, the head commit and the size and LFS "
                       "sha256 of every .bin and .safetensors file (HfApi.model_info(files_metadata=True) at the head "
                       "commit). Uniqueness is over all branches, main excluded. No weight bytes were fetched."),
               branches={args.repo: branches}, shared_hashes={args.repo: shared_hashes(branches)})
    args.out.write_text(json.dumps(rec, indent=1))
    os.remove(partial)
    sh = rec["shared_hashes"][args.repo]
    print(f"{args.repo}: {len(branches)} branches; {len(sh)} hashes shared by more than one branch (main excluded)")
    for h, b in sh.items():
        print(f"  {h[:16]} on {len(b)}: {b[:8]}{' …' if len(b) > 8 else ''}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
