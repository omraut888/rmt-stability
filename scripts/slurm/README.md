# Slurm jobs for the Amendment 9 extension (Explorer)

None of these jobs reads model weights. Each one sources `$RMT_ROOT/env.sh`, refuses to run if the repo at `$RMT_ROOT/repo` has uncommitted changes or untracked files, prints the commit it ran at, and pins the BLAS threads to `--cpus-per-task`.

Run everything from `$RMT_ROOT`, so that the `logs/` paths in the scripts resolve:

```bash
source /projects/aiskunks/raut.om/rmt-stability/env.sh   # sets RMT_ROOT and the caches
cd "$RMT_ROOT"
mkdir -p logs
git -C repo pull --ff-only && git -C repo status --short   # must print nothing
```

## 1. Reproduction check: 512 × 512 thresholds

```bash
sbatch repo/scripts/slurm/repro_check.sbatch
```

This re-derives the 512 × 512 thresholds (1000 simulations, seed 0, about 2–5 minutes) into `$RMT_ROOT/repro/<jobid>/` and compares them with `results/synthetic/regime_thresholds_70m_410m.json`. The end of `logs/rmt-repro-<jobid>.out` looks like this:

```
summary: Explorer vs committed 512x512 thresholds
  ipr_max          committed 4.196084882  explorer 4.196084882  abs diff 0  rel 0
  ...
largest absolute difference 0 (ks_max, relative 0)
IDENTICAL
```

Tiny nonzero differences (around 1e-12 relative) are possible from a different BLAS or CPU and are not a problem. Report the largest difference either way. A difference in the third significant digit means something else differs: stop and check.

## 2. Lock test: run_h5's flock on shared storage

Two jobs share one tag. The holder first runs a one-node test on its own (hold, refuse a second process, `kill -9`, take over the stale lock). It then holds a shared lock and waits for the challenger. The challenger must run on another node, be refused while the holder lives, and take over after the holder `kill -9`s its lock process.

```bash
TAG=$(date +%Y%m%d-%H%M%S)
sbatch --job-name=rmt-flock-holder repo/scripts/slurm/flock_test.sbatch holder "$TAG"
squeue -u "$USER" -n rmt-flock-holder -o "%.10i %.8T %N"   # repeat until RUNNING; note the node
NODE=<that node>
sbatch --job-name=rmt-flock-challenger --exclude="$NODE" repo/scripts/slurm/flock_test.sbatch challenger "$TAG"
```

Submit the challenger within 50 minutes of the holder starting. Both logs must end with `ALL PASS`:

- **`logs/rmt-flock-holder-<jobid>.out`:**
  - `PASS second process refused: REFUSED …`
  - `PASS stale lock of killed pid … taken over: ACQUIRED stale={"pid": …}`
  - `killed holder pid … with kill -9`
  - `ALL PASS`
- **`logs/rmt-flock-challenger-<jobid>.out`:**
  - `holder on <node A>, challenger on <node B>`
  - `PASS challenger refused while the holder lives: REFUSED …`
  - `PASS challenger took over the stale lock of pid … on <node A>: ACQUIRED stale=…`
  - `ALL PASS`

If the challenger prints `WARNING same node`, resubmit both with a new tag and the right `--exclude`. A `FAIL` on the two-node checks means the file system does not propagate `flock` across nodes. In that case, do not run two H5 jobs on one output folder from different nodes.

## 3. Thresholds for the six new shapes (A9.2)

```bash
sbatch repo/scripts/slurm/thresholds.sbatch            # 6 tasks, one shape each, on short
squeue -u "$USER" -n rmt-thresholds                    # progress: tail -f logs/rmt-thresholds-<jobid>_<task>.out
```

Task *i* runs shape *i* of `2560x2560 2560x10240 4096x4096 4096x16384 5120x5120 5120x20480` with seed *i*, which is what one uninterrupted A9.2 run would do. Each task asks for 16 CPUs, 32 GB and the 2-day limit. It writes a checkpoint every 5 simulations, logging lines like:

```
5120x20480: 35/1000 done, 3921s total, 112.0s per simulation this run
```

When a task finishes, the summary line for its shape is printed and `$RMT_ROOT/thresholds_parts/regime_thresholds_pythia_large.<shape>.json` is written.

**Expected runtimes.** These are rough Mac measurements scaled by m²n; Explorer's cores may be faster or slower:
- 2560 × 2560: about 1.5 h (5.1 s per simulation measured on 4 Mac threads);
- 2560 × 10240: about 4–6 h;
- 4096 × 4096: about 6 h;
- 4096 × 16384: about 16–23 h;
- 5120 × 5120: about 12 h;
- 5120 × 20480: about 30–45 h. This one is close to the 48 h budget, so watch the per-simulation time in its log after the first hour.

Peak memory for the largest shape should be a few GB; 32 GB leaves room. An interrupted task loses at most 5 simulations.

**If a task stops** (time limit, preemption, node failure), resubmit just that task with the same CPU count. It resumes from its checkpoint, and the result is bit-identical:

```bash
sbatch --array=5 repo/scripts/slurm/thresholds.sbatch
```

**A9.2 fallback.** The budget is 48 hours of compute per shape, logged as the `total` seconds. If a shape cannot reach 1000 within it, rerun that task with 500 simulations. The run keeps the first 500 simulations of the same stream, and the fallback must be recorded:

```bash
sbatch --array=5 --export=ALL,REPS=500 repo/scripts/slurm/thresholds.sbatch
```

**When all six parts exist**, merge them into the committed file and commit it before any gate runs on these shapes (A9.2 order). The merge is quick, so it can run on the login node:

```bash
cd "$RMT_ROOT/repo"
"$RMT_ROOT/env/bin/python" scripts/derive_regime_thresholds.py \
    --shapes 2560x2560 2560x10240 4096x4096 4096x16384 5120x5120 5120x20480 --reps 1000 --seed 0 \
    --merge --parts-dir "$RMT_ROOT/thresholds_parts" --out regime_thresholds_pythia_large.json
git add results/synthetic/regime_thresholds_pythia_large.json
git commit -m "thresholds: six new shapes (A9.2)" && git push
```

Keep `--reps 1000` in the merge even if a shape used the fallback. That shape's entry then carries `"reps": 500`, and `settings.fallback_shapes` lists it. Under A9.2, a trained matrix whose statistic lies inside such a shape's CI counts as undecided.
