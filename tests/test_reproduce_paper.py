"""reproduce_paper: every headline number matches its record; a wrong number is caught; every paper figure has a script."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reproduce_paper as rp  # noqa: E402


def test_all_headline_numbers_match_their_records():
    bad = [(n, p, v) for n, p, v, ok in rp.run_checks() if not ok]
    assert not bad, bad


def test_a_wrong_number_is_reported():
    checks = [("integer", 503, rp.stage1_trained_count, None), ("rounded", 3.5, lambda: rp.best_ratio_median("70m"), 1),
              ("missing file", 1, lambda: rp.load("no/such.json"), None)]
    assert [ok for *_, ok in rp.run_checks(checks)] == [False, False, False]


def test_every_figure_in_the_paper_has_a_script():
    assert rp.paper_figures()
    assert rp.unscripted_figures() == []
    for script in rp.FIGURE_SCRIPTS:
        assert (rp.FIG_DIR / script).exists(), script


def test_check_only_exits_zero():
    assert rp.main(["--check-only"]) == 0
