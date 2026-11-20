# Slurm jobs for the Amendment 9 extension (Explorer)

Jobs 1–3 read no model weights; jobs 4 to 6 download the checkpoints they name, at the commits pinned in `results/extension/hf_meta.json` (job 6: in `results/extension/lfs_hash_audit.json`), and delete them afterwards. Each job sources `$RMT_ROOT/env.sh`, refuses to run if the repo at `$RMT_ROOT/repo` has uncommitted changes or untracked files, prints the commit it ran at, and pins the BLAS threads to `--cpus-per-task`.

Every job sets `RMT_ROOT=/projects/aiskunks/raut.om/rmt-stability` if it is empty, and runs with `--chdir` set to that folder, so its log goes to `$RMT_ROOT/logs/` wherever you submit from. That folder must exist, or Slurm writes no log at all. Set up once per login:

```bash
source /projects/aiskunks/raut.om/rmt-stability/env.sh   # sets RMT_ROOT and the caches
cd "$RMT_ROOT"
mkdir -p logs
git -C repo pull --ff-only && git -C repo status --short   # must print nothing
```

## Where results go, and copying them back to the Mac

The cluster checkout `$RMT_ROOT/repo` only ever changes through `git pull`. Every extension script (`format_check.py`, `step0_extension.py` and those that follow) writes its results to `--out-dir`, which defaults to `$RMT_OUTPUT_DIR`. `common.sh` sets that to `$RMT_ROOT/outputs`. A job that leaves the checkout dirty anyway prints a `WARNING` at the end of its log. Scripts refuse to overwrite a result that exists in `outputs/` or is already committed in `results/extension/`.

Results are committed from the Mac. Copy the files meant for git, plus the job logs, with one `rsync` each. Run these on the Mac, in the repo:

```bash
EXP=explorer                                     # ssh alias for Explorer
R=/projects/aiskunks/raut.om/rmt-stability
# results: committed files only (the *_full.json records and .npz sketches stay on the cluster)
rsync -av --ignore-existing --exclude='*_full.json' --include='<pattern>' --exclude='*' \
    "$EXP:$R/outputs/" results/extension/
# logs
rsync -av --ignore-existing --include='<log pattern>' --exclude='*' "$EXP:$R/logs/" results/extension/cluster_logs/
```

Each step below gives its patterns. After copying, `git status` should list only the new files. Commit and push from the Mac, then `git -C repo pull --ff-only` on Explorer before the next job.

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

Submit the challenger within 40 minutes of the holder's shared lock being ready. Both logs must end with `ALL PASS`:

- **`logs/rmt-flock-holder-<jobid>.out`:**
  - `warm-up done in … s (run_h5 import took … s)`
  - `one_node_holder holding the lock: started in … s, pid …`
  - `PASS second process refused: REFUSED …`
  - `PASS stale lock of killed pid … taken over after … s: ACQUIRED stale={"pid": …}`
  - `shared_holder holding the lock: started in … s, pid …`
  - `killed shared holder pid … with kill -9`
  - `ALL PASS`
- **`logs/rmt-flock-challenger-<jobid>.out`:**
  - `warm-up done in … s`, then `holder ready after … s`
  - `holder on <node A>, challenger on <node B>`
  - `PASS challenger (lock held on <node A>) refused: REFUSED …`
  - `PASS challenger took over the stale lock of pid … on <node A> after … s: ACQUIRED stale=…`
  - `ALL PASS`

**Startup.** Each job first imports `run_h5` (and through it torch) once and prints the time; on a cold node with the environment on network storage that can take minutes, and it warms the file cache for the helpers that follow. A helper that has not taken its lock within `FLOCK_STARTUP_WAIT` seconds (default 300), or that exits early, is a `FAIL`. Every `FAIL` prints the helper's exit code and its stdout and stderr, which are also kept under `$RMT_ROOT/flock_test/<TAG>/helpers/`. A `try` helper that exits with anything other than 3 (refused) or 0 (acquired) is an error, never counted as a refusal.

**Timeouts.** If the holder job ends before holding the shared lock, it writes `holder.failed` and the challenger stops at once with `FAIL holder reported a failure`. If the holder never becomes ready, the challenger stops after `FLOCK_HOLDER_WAIT` seconds (default 1200) with `FAIL holder never signalled ready`. The holder waits `FLOCK_CHALLENGER_WAIT` seconds (default 2400) for the challenger. Override any of them with `--export=ALL,FLOCK_STARTUP_WAIT=600`.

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

## 4. Format check (A9.4): Pythia-1B step36000, F32 safetensors vs fp16 `.bin`

Step 3 of A9.8's order. Run it only after the thresholds are pushed (done: `56f7457`), and before any step-0 check, H6 or H7 checkpoint is read.

```bash
source /projects/aiskunks/raut.om/rmt-stability/env.sh
cd "$RMT_ROOT" && mkdir -p logs
git -C repo pull --ff-only && git -C repo status --short   # must print nothing
df -h "$RMT_STREAM_DIR"                                    # needs about 6.1 GB free (or set RMT_STREAM_BUDGET_GB)
sbatch repo/scripts/slurm/format_check.sbatch
```

The job downloads `config.json`, `model.safetensors` (4.05 GB, F32) and `pytorch_model.bin` (2.09 GB, fp16) at commit `f53e921…`. It checks the commit and the file sizes against `hf_meta.json`, and confirms the stored dtypes are float32 and float16. It then computes every A9.4 statistic for all 96 matrices from both files and deletes the download. Expect about 30–60 minutes of compute plus the download.

Each matrix prints one line: safetensors value, then `.bin` value, for bulk KS, best-case KS, bulk IPR and r, then the (a), best-case (a) and (b) flags as P/F. A line where the two formats decide differently ends with `<-- DECISION DIFFERS`. The log ends with:

```
summary (A9.4 format check, Pythia-1B step36000: F32 safetensors vs fp16 .bin)
  bulk_ks   largest |diff| … at …
  best_ks   largest |diff| … at …
  bulk_ipr  largest |diff| … at …
  r_tw99    largest |diff| … at …
  pass_a       passes: safetensors …, bin …; differing decisions 0 []
  pass_a_best  passes: safetensors …, bin …; differing decisions 0 []
  pass_b       passes: safetensors …, bin …; differing decisions 0 []
VERDICT PASS: A9.4: no gate decision differs; the fp16 .bin files are used throughout (A9.1)
```

- **`VERDICT PASS`** (exit 0): the fp16 `.bin` files are used for everything that follows.
- **`VERDICT STOP`** (exit 2; Slurm shows the job as FAILED): a gate decision differs. Under A9.4 the extension stops, and the difference is reported before anything else is read. Do not start the step-0 checks; send the log.
- Any other failure (download, size or dtype mismatch, traceback) writes no result. Fix the cause and resubmit.

**Done:** job 11703865, `VERDICT PASS`, committed as `d01ea5e`. The script refuses to run again, because `results/extension/format_check.json` is committed. It writes to `$RMT_ROOT/outputs/`; copy-back patterns are `--include='format_check.json'` and `--include='rmt-format-<jobid>.out'`. `format_check_full.json` (the same plus every matrix's singular values) stays on the cluster, as the full records of earlier stages do.

**One-time cleanup** (that run wrote into the checkout, before results moved to `outputs/`). Move its two files out, then pull. The pull brings in the committed copy, and `cmp` confirms it is the same file:

```bash
cd "$RMT_ROOT" && mkdir -p outputs
mv repo/results/extension/format_check.json repo/results/extension/format_check_full.json outputs/
git -C repo pull --ff-only
cmp outputs/format_check.json repo/results/extension/format_check.json && echo "same file"
git -C repo status --short                                   # must print nothing
```

## 5. Step-0 checks (A9.3) and step-0 integrity (A9.7 (v)): all five models

Step 4 of A9.8's order. `scripts/step0_extension.py` refuses to start unless `results/extension/format_check.json` is committed with verdict PASS. It is a 5-task array, one model per task: 0 = 1B, 1 = 1.4B, 2 = 2.8B, 3 = 6.9B, 4 = 12B.

```bash
source /projects/aiskunks/raut.om/rmt-stability/env.sh
cd "$RMT_ROOT" && mkdir -p logs outputs
git -C repo pull --ff-only && git -C repo status --short    # must print nothing
df -h "$RMT_STREAM_DIR"                                     # all five at once need about 48.5 GB
sbatch repo/scripts/slurm/step0.sbatch
squeue -u "$USER" -n rmt-step0
```

If the stream folder has less than about 50 GB free, run at most two models at a time with `sbatch --array=0-4%2 repo/scripts/slurm/step0.sbatch`. The download sizes are 2.09, 2.93, 5.68, 13.85 and 23.84 GB.

Each task:
- downloads the model's step0 `config.json` and `pytorch_model*.bin` at the pinned commit;
- checks the file sizes against `hf_meta.json` and each `.bin` file's SHA-256 against the LFS sha256 the Hub lists;
- hashes every tensor;
- computes for every matrix the full-spectrum KS to MP, the TW99 count and KS / (a) threshold, plus a 200,000-position sketch;
- deletes the download.

Expected runtimes, from local SVD timings: 1B and 1.4B under 15 minutes, 2.8B about 20 minutes, 6.9B about 1 hour, 12B about 2 hours, plus downloads. The limit is 12 hours.

One line per matrix (`step0 <type> layer <i> <shape> | KS … (ok) | >TW99 … | KS/(a) …`); the log ends with:

```
summary (A9.3 step-0 check and A9.7 (v) integrity, pythia-<size> step0)
  max KS … (gate < 0.02); matrices not below it: 0 []
  matrices with a value above TW99: k of N (limit L) […]
  <type> KS/(a) median … [min, max]            (one line per type)
  identical 2-D tensors: […]
  identical matrices after loading: […]
  identical 1-D/other tensors: … groups (biases, norms expected)
  scaled copies (|corr| > 0.99): n […]
  other pairs with |corr| > 0.02: …; max |corr| of the rest …
VERDICT A9.3 PASS: A9.3: every matrix has KS < 0.02 and at most L of N matrices have a value above TW99
```

The limits L are 4 of 96 (1B), 5 of 144 (1.4B), 6 of 192 (2.8B and 6.9B) and 6 of 216 (12B). An A9.3 `FAIL` does not stop the extension. That model counts as not meeting H6 and H7, and its gates are reported descriptively. Copies found by the integrity scan are reported and change no count. All five results are committed whatever they show.

A task that fails partway (download, size or SHA mismatch, traceback) writes nothing. Resubmit just that task, for example `sbatch --array=4 repo/scripts/slurm/step0.sbatch`.

**Outputs** in `$RMT_ROOT/outputs/`, per model:
- `step0_check_<size>.json`: the A9.3 record (committed);
- `integrity_step0_<size>.json`: tensor hashes, copy groups, scaled copies (committed);
- `step0_check_<size>_full.json`: adds the singular values (stays on the cluster);
- `step0_sketch_<size>.npz`: the step-0 sketch of every matrix and of `embed_in`, kept for the later restart check (stays on the cluster; do not delete).

**Copy back and commit**, on the Mac, when all five tasks have finished:

```bash
cd ~/projects/rmt-stability
EXP=explorer; R=/projects/aiskunks/raut.om/rmt-stability
rsync -av --ignore-existing --exclude='*_full.json' --include='step0_check_*.json' \
    --include='integrity_step0_*.json' --exclude='*' "$EXP:$R/outputs/" results/extension/
rsync -av --ignore-existing --include='rmt-step0-<jobid>_*.out' --exclude='*' "$EXP:$R/logs/" results/extension/cluster_logs/
git status --short        # 10 result files and 5 logs
```

Then send me the summaries to verify before committing.

## 6. Provenance test (A9.10.2): Pythia-12B step143000, cosine only

All three `.bin` shards of 12B step143000 share their LFS hashes with other branches: shards 1 and 2 with step50000 and step58000, shard 3 with step58000. Under A9.10.2, step143000 is valid for H6 only if every shard is assigned to it. Run this before any H6 or H7 checkpoint is read.

```bash
source /projects/aiskunks/raut.om/rmt-stability/env.sh
cd "$RMT_ROOT" && mkdir -p logs outputs
git -C repo pull --ff-only && git -C repo status --short   # must print nothing
df -h "$RMT_STREAM_DIR"                                    # one shard (≤ 10 GB) at a time plus the 10 GB margin: about 20 GB free
sbatch repo/scripts/slurm/provenance.sbatch
```

The job:
- downloads each step143000 shard once (23.8 GB in all), checks its SHA-256 against the audit, sketches the restart matrices it stores (Q, K, V and mlp.dense_h_to_4h, at the A9.9 positions), then deletes it;
- reads the eligible neighbours step49000, step51000, step57000, step59000 and step142000 (about 119 GB in all), one shard at a time, with the same hash check;
- computes only sketch cosines: no spectral, gate or regime statistic.

Expect about 1–3 hours, almost all of it download. The limit is 12 hours.

The log ends with, per shard:

```
pytorch_model-0000k-of-00003.bin (sha256 …, n matrices)
  carrier  step50000 neighbour  step49000 (below): median cosine … [min, max]
  ...
  carrier step143000 d = …
  -> genuine at <branch>; <reason>
VERDICT VALID: every shared file is assigned to the target branch
```

- **`VERDICT VALID`** (exit 0): step143000 is used for 12B under H6.
- **`VERDICT INVALID`** (exit 2; Slurm shows FAILED): a shard is assigned elsewhere, or condition (i) or (ii) fails. 12B counts as not meeting H6 (A9.10.2). Do not read further 12B checkpoints; send the log.
- Any other failure (download, hash mismatch, traceback) writes no result. Fix the cause and resubmit.

**Copy back**, on the Mac:

```bash
cd ~/projects/rmt-stability
EXP=explorer; R=/projects/aiskunks/raut.om/rmt-stability
rsync -av --ignore-existing --include='provenance_12b_step143000.json' --exclude='*' "$EXP:$R/outputs/" results/extension/
rsync -av --ignore-existing --include='rmt-provenance-<jobid>.out' --exclude='*' "$EXP:$R/logs/" results/extension/cluster_logs/
git status --short        # 1 result file and 1 log
```

## 7. Main extension run (A9.8 step 5): H6/H7 inputs, A9.7 statistics, 2.8B replication, early OLMo

Every read here follows A9.10.2. `extension_run.py` and `olmo_early.py` pick the files from the hash audit before downloading, refuse a checkpoint with no verified file, and compare every downloaded file's SHA-256 with the audit before reading it. Per matrix they compute the A9.4 statistics (bulk KS, the A3.2 best-case fit, bulk IPR, r, excess kurtosis, the flags) through `extension_stats.matrix_record`. It gives the same numbers as `format_check.matrix_record` with 2 SVDs instead of 5 (tested). At step512, step1000, step36000, step72000 and step143000 they also record each matrix's sketch cosine with its own step0 and the median over the A9.9 set. `h6_h7.py` makes the A9.11.2 restart decision from two records: a median above 0.9 that is also more than 0.05 above the previous analysed checkpoint's (step512 for step1000, step36000 for step72000, step72000 for step143000).

### 7.0 Prerequisites (once, in this order)

1. **A9.3 results committed.** `extension_run.py` and `h6_h7.py` refuse without `results/extension/step0_check_<model>.json` for all five models. Copy them back as in section 5 and commit. Keep `outputs/step0_sketch_<model>.npz` on the cluster: they are the restart references.
2. **OLMo hash audit** (metadata only, on the Mac; 1,447 branches, about 30–60 minutes with rate-limit waits; resumable):
   ```bash
   cd ~/projects/rmt-stability
   PYTHONPATH=src:scripts .venv/bin/python scripts/lfs_hash_audit.py --repo allenai/OLMo-1B-0724-hf \
       --out results/extension/lfs_hash_audit_olmo.json
   git add results/extension/lfs_hash_audit_olmo.json && git commit -m "OLMo hash audit (A9.10.1 method)" && git push
   ```
   If it reports a shared hash on one of the 31 early branches, stop: that branch needs a provenance test first.
3. **2.8B format check** (A9.10.2, for the F16 shards used at step0 to step8000). About 11.1 GB, about 3 hours:
   ```bash
   sbatch repo/scripts/slurm/format_check_28b.sbatch
   ```
   Copy back `format_check_2.8b.json` and `rmt-format28-<jobid>.out`, check the verdict, commit, push and pull. This runs in Stage A of 7.2; on `VERDICT STOP`, see Stage B there.

### 7.1 Sizes

Estimates from the A9.4 job (1B: about 7 s per 2048³ unit of SVD work on 16 threads with the old 5-SVD code, about 3.2 s with the new code), scaled by m²n. The real times may be up to about 2× longer; the limits allow for that.

| Job | Tasks | Download per task | Compute per task | Total download |
|---|---|---|---|---|
| counted 12B | 9 | 23.84 GB | about 6 h | 214.6 GB |
| counted 6.9B | 9 | 13.85 GB | about 2.7 h | 124.7 GB |
| counted 1.4B | 9 | 2.93 GB | about 15 min | 26.4 GB |
| counted 1B | 9 | 2.09 GB | about 10 min | 18.8 GB |
| 2.8B format check | 1 | 11.1 GB | about 3 h | 11.1 GB |
| 2.8B replication | 8 | 5.55–5.68 GB | about 40 min | 44.6 GB |
| OLMo early | 31 | 5.12 GB | about 15 min | 158.7 GB |

Pythia comes to 440 GB (A9.8 planned about 435, plus the 2.8B format check), and OLMo to 159 GB. Everything is streamed: each task deletes its checkpoint when done. Disk in use at once is at most the throttle × the largest download: `%6` × 23.84 GB ≈ 143 GB for the counted array, because the 12B tasks run first. Set a budget so concurrent tasks cannot overfill the stream folder (`streaming.py` checks each download against it), e.g. `export RMT_STREAM_BUDGET_GB=170` before `sbatch`.

Memory: the largest matrix, 12B mlp (5120 × 20480 float64, 0.84 GB), needs about 5 GB with its SVD; one `.bin` shard is memory-mapped at a time. 64 GB per task is ample.

### 7.2 Commands

All jobs share one stream folder (`env.sh` sets `RMT_STREAM_DIR` unconditionally, so per-job folders are not possible) and therefore one budget, `RMT_STREAM_BUDGET_GB=170`. The throttles keep the combined peak under it: about 143 GB for the counted array while six 12B tasks run, 11.1 GB for the format check, and at most about 10–11 GB each for OLMo (`%2`) and 2.8B (`%2`). A download that would exceed the budget raises `DiskSpaceError` before anything is fetched. That task then fails and writes nothing; resubmit just its index.

**Stage A (now): the 2.8B format check, the 36 counted tasks and the 31 OLMo tasks.** 7.0 steps 1 and 2 are done (`d95eab7`, `b66d8e3`).

```bash
source /projects/aiskunks/raut.om/rmt-stability/env.sh
cd "$RMT_ROOT" && mkdir -p logs outputs
git -C repo pull --ff-only && git -C repo log --oneline -1   # c3a7878 or later
git -C repo status --short                                    # must print nothing
ls outputs/step0_sketch_{1b,1.4b,6.9b,12b}.npz               # restart references: all four must exist
export RMT_STREAM_BUDGET_GB=170
JF=$(sbatch --parsable repo/scripts/slurm/format_check_28b.sbatch)
JC=$(sbatch --parsable repo/scripts/slurm/extension.sbatch)          # 36 tasks, %6, 12B = tasks 0-8 first
JO=$(sbatch --parsable --array=0-30%2 repo/scripts/slurm/olmo_early.sbatch)
echo "format $JF  counted $JC  olmo $JO"
```

**Stage B (after `format_check_2.8b.json` shows PASS and is committed): the 2.8B exploratory tasks.**

```bash
source /projects/aiskunks/raut.om/rmt-stability/env.sh && cd "$RMT_ROOT"
git -C repo pull --ff-only && git -C repo status --short
export RMT_STREAM_BUDGET_GB=170
J0=$(sbatch --parsable --export=ALL,TASKSET=explore28 --array=0 repo/scripts/slurm/extension.sbatch)
sbatch --dependency=afterok:$J0 --export=ALL,TASKSET=explore28 --array=1-7%2 repo/scripts/slurm/extension.sbatch
```

Pulling while Stage A runs is safe: the pull only adds a result file, and tasks that start later record the newer `code_commit`.

On `VERDICT STOP`, do not run Stage B as written. Task 0 (step0) and tasks 1–5 read the F16 shards and refuse. Tasks 6–7 (step36000 and step72000, from the `.bin`) would still run, but they need task 0's step-0 sketch for the cosines with step0. Send the log first.

**Monitoring.**

```bash
squeue -u "$USER" -o "%.18i %.14j %.8T %.10M %.6C %R"
sacct -j "$JC" --format=JobID%20,State,Elapsed,MaxRSS,ExitCode | less
tail -f logs/rmt-ext-${JC}_0.out                                   # 12B step0
grep -l "^wrote" logs/rmt-ext-${JC}_*.out | wc -l                  # finished counted tasks (of 36)
grep -lE "Traceback|Error|refus|invalid" logs/rmt-ext-*.out logs/rmt-olmo-early-*.out logs/rmt-format28-*.out
ls outputs/ext_*_*.json | grep -v _full | wc -l; ls outputs/olmo_early_*.json | grep -v _full | wc -l
du -sh "$RMT_STREAM_DIR"                                           # should stay under 170 GB
```

Expected times:
- format check: about 3 h;
- each 12B task: about 6 h; each 6.9B task: about 2.7 h; the counted array as a whole: roughly 14–20 h;
- each OLMo task: about 15 min;
- each 2.8B task: about 40 min.

These are scaled from the A9.4 job, so allow up to about 2×.

Each task logs one line per matrix: bulk KS, best-case KS and σ/σ̂ (`EDGE` if on the grid boundary), IPR, r and kurtosis, plus `cos0` at step512, step1000, step36000, step72000 and step143000. The log ends with pass counts per type, the median cosine with step0 where it is recorded, and the `wrote …` line.

A task that stops partway resumes from `outputs/ext_<model>_<rev>.partial.json` when resubmitted with the same index, e.g. `sbatch --array=3 repo/scripts/slurm/extension.sbatch`. A task that refuses (invalid checkpoint, hash mismatch, missing prerequisite, `DiskSpaceError`) writes nothing; send its log.

### 7.3 Copy back, then H6/H7

On the Mac, when tasks finish (repeat as they come in):

```bash
cd ~/projects/rmt-stability
EXP=explorer; R=/projects/aiskunks/raut.om/rmt-stability
rsync -av --ignore-existing --exclude='*_full.json' --exclude='*.partial.json' \
    --include='ext_*.json' --include='olmo_early_*.json' --exclude='*' "$EXP:$R/outputs/" results/extension/
rsync -av --ignore-existing --include='rmt-ext-*.out' --include='rmt-olmo-early-*.out' --exclude='*' \
    "$EXP:$R/logs/" results/extension/cluster_logs/
```

When all 36 counted records are in, the confirmatory analysis reads only committed files and prints the verdicts:

```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/h6_h7.py          # writes results/extension/h6_h7.json
PYTHONPATH=src:scripts .venv/bin/python scripts/extension_summary.py
PYTHONPATH=src:scripts .venv/bin/python scripts/olmo_early.py --summarize
```

`h6_h7.py` checks each record against the A9.10.2 selection, the pinned commit and the committed thresholds. It then applies the A9.5/A9.6 counts, the undecided rules (grid boundary for H6; A9.2 fallback CI for both), the A9.3, restart, A9.10.2 and A9.10.3 consequences, and the 4-of-5 kill. It ends with `VERDICT H6: …` and `VERDICT H7: …`.

## 8. Amendment 11 (exploratory): rank-matched control and descriptive analyses

All four jobs run `scripts/a11.py`; none downloads weights. Order (A11.4), each step committed before the next:

1. `a11_xhat.sbatch` (2 tasks: 1b, 12b) reads `$RMT_OUTPUT_DIR/ext_<model>_step143000_full.json`; 160m runs on the Mac
   (`python scripts/a11.py xhat --model 160m --out-dir results/extension`). Commit `results/extension/a11_xhat_{160m,1b,12b}.json`.
2. `a11_control.sbatch` (36 cells, `%6`, about 36 node-hours; the 5120 x 20480 cells take about 4 h each). S2 cells refuse
   to start without the committed x_hat files. Summarize with `a11.py control-summary --in-dir <folder of cell files>`.
3. `a11_ff_thresholds.sbatch` (8 shapes); commit `results/extension/a11_ff_thresholds_*.json`.
4. `a11_post.sbatch` (6 tasks: ecdf 1b, 12b; ff-real 1b, 1.4b, 6.9b, 12b); 160m ecdf and ff-real run on the Mac.

### Amendment 15 (descriptive): curves and fixed-fraction statistic on re-simulated controls

`a11_control_desc.sbatch` (12 tasks, cells 24-35, the 5120 shapes; `%6`) runs `a11.py control-desc`. The 768 and 2048
cells (0-23) run on the Mac (`for c in $(seq 0 23); do python scripts/a11.py control-desc --cell $c --out-dir results/extension; done`).
Each task re-simulates replicates 0-9 of its cell from the committed seeds and checks them against the committed cell record
before computing anything (A15.1). Commit `results/extension/a11_control_desc_cell*.json` with the logs.
