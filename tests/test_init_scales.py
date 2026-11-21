"""init_scales: configured initialization std per Pythia matrix type, from the vendored sources."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import init_scales as isc  # noqa: E402


def test_config_parser_handles_dash_and_underscore_keys(tmp_path):
    p = tmp_path / "c.yml"
    p.write_text('{\n  # comment\n  "num-layers": 6,\n  "checkpoint-num-layers": 1,\n'
                 '  "hidden_size": 512,\n  "init_method": "small_init",\n}\n')
    assert isc.read_config(p) == dict(num_layers=6, hidden_size=512, init_method="small_init")


def test_neox_defaults_and_module_assignment():
    neox = isc.SRC / "gpt-neox-v1.0"
    d = isc.neox_defaults(neox / "neox_args.py")
    assert d["init_method"] == "normal" and d["output_layer_init_method"] == "scaled_normal"
    assert d["init_method_std"] == 0.02
    which = isc.output_modules(neox / "transformer.py")
    assert which == {"query_key_value": "init_method", "dense_h_to_4h": "init_method",
                     "dense": "output_layer_init_method", "dense_4h_to_h": "output_layer_init_method"}


def test_std_expressions_match_the_documented_formulas():
    f = isc.init_std_functions(isc.SRC / "gpt-neox-v1.0" / "init_functions.py")
    a = isc.Args(num_layers=12, hidden_size=768, init_method_std=0.02)
    assert f["small_init"](a) == pytest.approx(math.sqrt(2 / (5 * 768)))
    assert f["wang_init"](a) == pytest.approx(2 / 12 / math.sqrt(768))
    assert f["normal"](a) == pytest.approx(0.02)
    assert f["scaled_normal"](a) == pytest.approx(0.02 / math.sqrt(24))


def test_scales_match_init_verification_and_160m_weights():
    s = isc.scales()
    # Pythia-160M step0 weights (init_verification.md): other 0.02278-0.02286, output 0.00601-0.00602
    assert s["160m"]["other_std"] == pytest.approx(0.02282, abs=5e-5)
    assert s["160m"]["output_std"] == pytest.approx(0.00601, abs=1e-5)
    assert s["6.9b"]["from_neox_default"] == ["init_method", "init_method_std", "output_layer_init_method"]
    assert s["12b"]["output_to_other_ratio"] == pytest.approx(1 / math.sqrt(72))
    assert all(v["output_to_other_ratio"] < 1 for v in s.values())


def test_committed_record_is_current():
    rec = json.loads(isc.OUT.read_text())
    assert rec["sources"] == {str(p.relative_to(ROOT)): isc.sha256(p)
                              for p in sorted(isc.SRC.rglob("*")) if p.is_file() and p.suffix in (".py", ".yml")}
    fresh = isc.scales()
    for m, v in rec["models"].items():
        assert v["output_to_other_ratio"] == pytest.approx(fresh[m]["output_to_other_ratio"])


def test_refuses_to_overwrite(tmp_path):
    out = tmp_path / "x.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        isc.main(["--out", str(out)])
