"""H5 evaluations (PREREGISTRATION.md, Amendment 4) for one model and checkpoint.

Computes the unmodified baseline, then, for every unit (one matrix type in one
layer), every intervention (bulk randomization, subspace-matched noise,
isotropic noise; rmt.intervene) and every draw (3), at 100% dose: the per-window
NLL on the frozen eval set. Per-unit evals rerun the forward pass from the
unit's layer on the cached residual stream entering it (eval_ppl.Evaluator).
r is the TW99 outlier count from the gate code (stage1_gate_and_regime.spectrum),
computed on each matrix at this checkpoint.

--secondary adds the all-layers per-type dose-response: each matrix type in all
layers at once, the same three interventions at doses 10, 25, 50 and 100%,
3 draws, with each matrix's noise matched to its own ||W' - W||_F.

Outputs in results/h5/<model>/<checkpoint>/:
  baseline.npy                              unmodified model, per-window NLL
  unit/<type>.L<layer>/<intervention>.d100.draw<j>.npy
  type/<type>/<intervention>.d<dose>.draw<j>.npy
  draws.jsonl     one line per draw: seed, r, k, ||W' - W||_F and checks
  evals.jsonl     one line per eval: file, seconds, device, time stamp
  manifest.json   design, eval-token hash, device, batch size, versions, git commit
  .lock           holder of the run folder (pid, host, start time); empty when free
Resumable: an eval whose .npy exists is skipped, and files are written
atomically through a temp file unique to the process. Only one process may use
a run folder: a second run_h5 on the same folder refuses to start. A restart with a different design, eval set, device or batch size is
refused. Batch size is fixed per model (BATCH_SIZE); it is not part of the
registered design and changes the per-window NLL only by float rounding.
Nothing here prints an NLL; scripts/analyze_h5.py reads the outputs.

--layers, --types and --draws restrict the run, for smoke tests only; the
manifest records the restriction and analyze_h5.py treats the run as incomplete.
"""
import argparse
import atexit
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers

from eval_ppl import EVAL_CONFIG, Evaluator, eval_tokens, load_model, tokens_sha256
from pythia import TYPES
from rmt.intervene import INTERVENTIONS, draw
from rmt.surgery import get_matrix, modified
from stage1_gate_and_regime import spectrum

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "results" / "h5"
DRAWS = 3
PRIMARY_DOSE = 1.0
DOSES = [0.1, 0.25, 0.5, 1.0]
LOCK_NAME = ".lock"
BATCH_SIZE = {"70m": 2, "160m": 2, "410m": 1}  # windows per forward pass, fixed per model


def seed_for(*parts):
    """Stable 64-bit seed for one draw, from its identifiers."""
    key = "/".join(["h5", *map(str, parts)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def pct(dose):
    return f"d{round(dose * 100):03d}"


def unit_file(out, t, layer, x, j):
    return out / "unit" / f"{t}.L{layer:02d}" / f"{x}.{pct(PRIMARY_DOSE)}.draw{j}.npy"


def type_file(out, t, dose, x, j):
    return out / "type" / t / f"{x}.{pct(dose)}.draw{j}.npy"


def save_atomic(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


class RunLocked(RuntimeError):
    pass


def acquire_lock(out):
    """Hold an exclusive flock on out/.lock until the process exits; returns (file, stale holder or None).

    The kernel drops a flock when its holder dies, so a lock file that still names
    a holder but can be locked is stale (that run crashed or was killed): it is
    taken over and the stale holder returned. The file is never deleted, only
    emptied on exit, so every process locks the same inode.
    """
    fh = open(out / LOCK_NAME, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        holder = fh.read().strip() or "unknown holder"
        fh.close()
        raise RunLocked(f"{out} is in use by another run_h5 ({holder}); refusing to start") from None
    fh.seek(0)
    stale = fh.read().strip() or None
    fh.truncate(0)
    fh.write(json.dumps(dict(pid=os.getpid(), host=socket.gethostname(),
                             started=datetime.now().isoformat(timespec="seconds"))))
    fh.flush()

    def release():
        if not fh.closed:
            fh.truncate(0)
            fh.close()  # closing drops the flock
    atexit.register(release)
    return fh, stale


def git_commit():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
        return dict(commit=head, dirty=dirty)
    except OSError:
        return dict(commit=None, dirty=None)


class Log:
    """Append-only JSONL logs and the timing record used to spot thermal throttling."""

    def __init__(self, out, device):
        self.draws = open(out / "draws.jsonl", "a")
        self.evals = open(out / "evals.jsonl", "a")
        self.device, self.times, self.skipped = device, [], 0

    def draw(self, **rec):
        self.draws.write(json.dumps(dict(rec, time=datetime.now().isoformat(timespec="seconds"))) + "\n")
        self.draws.flush()

    def eval(self, path, out, seconds):
        self.times.append(seconds)
        rel = str(path.relative_to(out))
        self.evals.write(json.dumps(dict(file=rel, seconds=round(seconds, 3), device=self.device,
                                         time=datetime.now().isoformat(timespec="seconds"))) + "\n")
        self.evals.flush()
        recent = np.median(self.times[-20:])
        first = np.median(self.times[:20])
        print(f"[{datetime.now():%H:%M:%S}] {rel}: {seconds:.2f}s (median of last 20 {recent:.2f}s, "
              f"{recent / first:.2f}x the first 20)", flush=True)


def prepare(W):
    """(r, svd) for one oriented matrix: r from the gate code, SVD reused across doses and draws."""
    return spectrum(W)[2], np.linalg.svd(W, full_matrices=False)


def checks(W, d, r, svd):
    """Logged per draw: singular-value error of W', top-r leakage of the subspace noise."""
    U, s, Vt = svd
    E = d.subspace - W
    scale = max(np.linalg.norm(E), 1e-300)
    return dict(sv_max_abs_err=float(np.abs(np.linalg.svd(d.bulk, compute_uv=False) - s).max()),
                subspace_top_leak=float(max(np.abs(U[:, :r].T @ E).max(initial=0.0),
                                            np.abs(E @ Vt[:r].T).max(initial=0.0)) / scale))


def run_units(ev, out, log, ctx, layers, types, draws):
    model = ev.model
    for layer in layers:
        if all(unit_file(out, t, layer, x, j).exists() for t in types for j in range(draws) for x in INTERVENTIONS):
            log.skipped += len(types) * draws * len(INTERVENTIONS)
            continue
        ev.stream(layer)  # on the unmodified model: every modification below is undone on exit
        for t in types:
            files = {(j, x): unit_file(out, t, layer, x, j) for j in range(draws) for x in INTERVENTIONS}
            if all(f.exists() for f in files.values()):
                log.skipped += len(files)
                continue
            W = get_matrix(model, layer, t)
            r, svd = prepare(W)
            for j in range(draws):
                if all(files[j, x].exists() for x in INTERVENTIONS):
                    log.skipped += len(INTERVENTIONS)
                    continue
                seed = seed_for(*ctx, "unit", t, layer, pct(PRIMARY_DOSE), j)
                d = draw(W, r, PRIMARY_DOSE, seed, svd)
                log.draw(scope="unit", type=t, layer=layer, dose=PRIMARY_DOSE, draw=j, seed=seed, r=r,
                         shape=list(W.shape), k=len(d.treated), norm=d.norm, **checks(W, d, r, svd))
                for x in INTERVENTIONS:
                    f = files[j, x]
                    if f.exists():
                        log.skipped += 1
                        continue
                    t0 = time.perf_counter()
                    with modified(model, [(layer, t, d[x])]):
                        nll = ev.nll_from(layer)
                    log.eval(f, out, time.perf_counter() - t0)
                    save_atomic(f, nll)


def run_types(ev, out, log, ctx, layers, types, draws):
    model = ev.model
    for t in types:
        files = {(dose, j, x): type_file(out, t, dose, x, j) for dose in DOSES for j in range(draws)
                 for x in INTERVENTIONS}
        if all(f.exists() for f in files.values()):
            log.skipped += len(files)
            continue
        mats = {layer: get_matrix(model, layer, t) for layer in layers}
        prep = {layer: prepare(W) for layer, W in mats.items()}
        for dose in DOSES:
            for j in range(draws):
                if all(files[dose, j, x].exists() for x in INTERVENTIONS):
                    log.skipped += len(INTERVENTIONS)
                    continue
                ds = {}
                for layer, W in mats.items():
                    r, svd = prep[layer]
                    seed = seed_for(*ctx, "type", t, layer, pct(dose), j)
                    ds[layer] = draw(W, r, dose, seed, svd)
                    log.draw(scope="type", type=t, layer=layer, dose=dose, draw=j, seed=seed, r=r,
                             shape=list(W.shape), k=len(ds[layer].treated), norm=ds[layer].norm,
                             **checks(W, ds[layer], r, svd))
                for x in INTERVENTIONS:
                    f = files[dose, j, x]
                    if f.exists():
                        log.skipped += 1
                        continue
                    t0 = time.perf_counter()
                    with modified(model, [(layer, t, d[x]) for layer, d in ds.items()]):
                        nll = ev.nll()
                    log.eval(f, out, time.perf_counter() - t0)
                    save_atomic(f, nll)


def check_manifest(out, manifest):
    path = out / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        keys = ["model", "checkpoint", "design", "eval_tokens_sha256", "device", "batch_size"]
        diff = [k for k in keys if old.get(k) != manifest.get(k)]
        if diff:
            sys.exit(f"{path} differs in {diff}; refusing to mix runs (move the old outputs first)")
        manifest["started"] = old["started"]
        manifest["resumed"] = old.get("resumed", []) + [datetime.now().isoformat(timespec="seconds")]
        manifest["secondary"] = old.get("secondary", False) or manifest["secondary"]
    path.write_text(json.dumps(manifest, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["70m", "160m", "410m"])
    ap.add_argument("--checkpoint", required=True, choices=["step0", "step143000"])
    ap.add_argument("--secondary", action="store_true", help="also run the all-layers per-type dose-response")
    ap.add_argument("--device", default=None, help="default: mps if available")
    ap.add_argument("--out", type=Path, default=OUT_ROOT, help="output root (default results/h5)")
    ap.add_argument("--layers", type=int, nargs="+", help="smoke tests only: restrict layers")
    ap.add_argument("--types", nargs="+", choices=TYPES, help="smoke tests only: restrict matrix types")
    ap.add_argument("--draws", type=int, default=DRAWS, help="smoke tests only: fewer draws")
    args = ap.parse_args()

    out = args.out / args.model / args.checkpoint
    out.mkdir(parents=True, exist_ok=True)
    try:
        _lock, stale = acquire_lock(out)  # before anything in out is read or written
    except RunLocked as e:
        sys.exit(str(e))
    if stale:
        print(f"stale lock in {out} ({stale}): its holder is no longer running; taking over", flush=True)

    model = load_model(args.model, args.checkpoint, args.device)
    n_layers = model.config.num_hidden_layers
    layers = args.layers if args.layers is not None else list(range(n_layers))
    types = args.types or TYPES
    restricted = args.layers is not None or args.types is not None or args.draws != DRAWS

    tokens = eval_tokens()
    ev = Evaluator(model, tokens, BATCH_SIZE[args.model])
    device = str(ev.device)
    design = dict(amendment="A4", draws=args.draws, primary_dose=PRIMARY_DOSE, interventions=list(INTERVENTIONS),
                  layers=layers, types=types, n_layers=n_layers, secondary_doses=DOSES, restricted=restricted)
    manifest = dict(model=args.model, checkpoint=args.checkpoint, design=design, device=device,
                    batch_size=ev.batch_size, secondary=args.secondary,
                    eval_tokens_sha256=tokens_sha256(tokens),
                    eval_config_sha256=hashlib.sha256(EVAL_CONFIG.read_bytes()).hexdigest(),
                    torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                    git=git_commit(), started=datetime.now().isoformat(timespec="seconds"))
    check_manifest(out, manifest)
    print(f"pythia-{args.model}@{args.checkpoint} on {device}, batch {ev.batch_size}: {len(layers)} layers x {len(types)} types x "
          f"{len(INTERVENTIONS)} interventions x {args.draws} draws{' + secondary' if args.secondary else ''}"
          f"{' (RESTRICTED: smoke test)' if restricted else ''} -> {out}", flush=True)

    log = Log(out, device)
    start = time.perf_counter()
    if not (out / "baseline.npy").exists():
        t0 = time.perf_counter()
        nll = ev.nll()
        log.eval(out / "baseline.npy", out, time.perf_counter() - t0)
        save_atomic(out / "baseline.npy", nll)
    ctx = (args.model, args.checkpoint)
    run_units(ev, out, log, ctx, layers, types, args.draws)
    if args.secondary:
        run_types(ev, out, log, ctx, layers, types, args.draws)

    total = time.perf_counter() - start
    print("\nsummary")
    print(f"pythia-{args.model}@{args.checkpoint}: {len(log.times)} evals run, {log.skipped} skipped (done before),"
          f" {total / 60:.1f} min")
    if log.times:
        t = np.array(log.times)
        print(f"seconds per eval: median {np.median(t):.2f}, min {t.min():.2f}, max {t.max():.2f}; "
              f"last 20 vs first 20 medians {np.median(t[-20:]) / np.median(t[:20]):.2f}x")


if __name__ == "__main__":
    main()
