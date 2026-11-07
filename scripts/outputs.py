"""Where Amendment 9 extension scripts write their results.

On the cluster the repo checkout must stay clean (scripts/slurm/common.sh refuses
to start a job on a dirty tree), so results go outside it:

  --out-dir DIR       explicit location (every extension script has this flag)
  $RMT_OUTPUT_DIR     otherwise, if set (common.sh sets it to $RMT_ROOT/outputs)
  $RMT_ROOT/outputs   otherwise, if RMT_ROOT is set
  results/extension/  otherwise (a local run on the Mac, outside Slurm)

Results are copied into results/extension/ on the Mac and committed there
(scripts/slurm/README.md). A result is never overwritten: refuse_existing stops
a script if any of its output files exists in the output folder or is already
committed in results/extension/.
"""
import os
from pathlib import Path

COMMITTED_DIR = Path(__file__).resolve().parents[1] / "results" / "extension"


def default_out_dir():
    if os.environ.get("RMT_OUTPUT_DIR"):
        return Path(os.environ["RMT_OUTPUT_DIR"])
    if os.environ.get("RMT_ROOT"):
        return Path(os.environ["RMT_ROOT"]) / "outputs"
    return COMMITTED_DIR


def add_out_dir(parser):
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output folder (default: $RMT_OUTPUT_DIR, else $RMT_ROOT/outputs, "
                             "else results/extension/)")


def out_dir(arg):
    """The output folder for a parsed --out-dir value (None: the default), created if needed."""
    d = Path(arg) if arg is not None else default_out_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def refuse_existing(folder, names, committed_dir=None):
    """Exit if any output name exists in folder or in the committed results; never overwrite a result."""
    committed_dir = COMMITTED_DIR if committed_dir is None else committed_dir
    found = [p for n in names for p in {Path(folder) / n, Path(committed_dir) / n} if p.exists()]
    if found:
        raise SystemExit(f"refusing to overwrite existing results: {', '.join(map(str, sorted(found)))}")
