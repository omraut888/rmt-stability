"""Initialization standard deviations of the Pythia weight matrices, from configuration alone.

Reads the Pythia training configs (configs/pythia_init/pythia/pythia-<size>.yml) and the
GPT-NeoX v1.0 sources that interpret them (configs/pythia_init/gpt-neox-v1.0/), and writes
results/extension/init_scales.json: for each model, the initialization method and standard
deviation of each matrix type and the ratio of the output-projection std to the std of the
other matrices. Provenance of the vendored files is in configs/pythia_init/SOURCES.md.

Metadata only: no weight is read and nothing is downloaded. Everything is taken from the
vendored files rather than restated here:
- the four settings of each config (num_layers, hidden_size, init_method,
  output_layer_init_method), with GPT-NeoX's defaults from neox_args.py where a config sets
  none (Pythia-6.9B and 12B set no init method);
- the mapping from method name to init function (get_init_methods in init_functions.py) and
  each function's std expression, evaluated from its source;
- which matrices receive output_layer_init_method (transformer.py).

The ratio is a property of the configured initialization. It is not a measurement and says
nothing about why any matrix fails gate (a).

Refuses to overwrite an existing record unless --force is given.
"""
import argparse
import ast
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "configs" / "pythia_init"
OUT = ROOT / "results" / "extension" / "init_scales.json"
MODELS = ["70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b"]
KEYS = ["num_layers", "hidden_size", "init_method", "output_layer_init_method", "init_method_std"]
# Repo matrix-type name -> GPT-NeoX v1.0 module attribute (transformer.py). Q, K and V are slices
# of the fused query_key_value matrix, so they share its initialization.
MODULES = {"Q": "query_key_value", "K": "query_key_value", "V": "query_key_value",
           "attention.dense": "dense", "mlp.dense_h_to_4h": "dense_h_to_4h",
           "mlp.dense_4h_to_h": "dense_4h_to_h"}
OUTPUT_TYPES = ("attention.dense", "mlp.dense_4h_to_h")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_config(path):
    """The KEYS a Pythia config sets. GPT-NeoX treats '-' and '_' in keys as the same."""
    text = Path(path).read_text()
    out = {}
    for key in KEYS:
        pat = r'"' + key.replace("_", "[-_]") + r'"\s*:\s*([^,\n}]+)'
        hits = re.findall(pat, text)
        if len(hits) > 1:
            raise ValueError(f"{path}: {key} set {len(hits)} times")
        if hits:
            out[key] = json.loads(hits[0].strip())
    return out


def neox_defaults(path):
    """Defaults of KEYS from the NeoXArgs dataclasses in neox_args.py."""
    out = {}
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and node.target.id in KEYS and node.value is not None):
            out[node.target.id] = ast.literal_eval(node.value)
    return out


def init_std_functions(path):
    """method name -> function(args) giving the std, built from init_functions.py.

    get_init_methods maps each name to a call such as wang_init_method(args.num_layers,
    args.hidden_size); the called function's std is the std= keyword of its normal_ call,
    resolved through a local `std = ...` assignment when there is one."""
    tree = ast.parse(Path(path).read_text())
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    def std_expr(fdef):
        assigns = {t.id: n.value for n in ast.walk(fdef) if isinstance(n, ast.Assign)
                   for t in n.targets if isinstance(t, ast.Name)}
        for n in ast.walk(fdef):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "normal_":
                kw = {k.arg: k.value for k in n.keywords}
                if "std" in kw:
                    e = kw["std"]
                    return assigns.get(e.id, e) if isinstance(e, ast.Name) else e
        return None

    def make(fdef, call):
        expr = std_expr(fdef)
        if expr is None:
            return None
        params = [a.arg for a in fdef.args.args]
        code = compile(ast.Expression(expr), path.name, "eval")

        def std(args):
            env = {p: getattr(args, a.attr) for p, a in zip(params, call.args)}
            return eval(code, {"math": math}, env)
        return std

    out = {}
    get = next(n for n in ast.walk(funcs["get_init_methods"]) if isinstance(n, ast.FunctionDef) and n.name == "_get")
    for node in ast.walk(get):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            name = node.test.comparators[0].value
            ret = node.body[0]
            if isinstance(ret, ast.Return) and isinstance(ret.value, ast.Call):
                call = ret.value
                f = make(funcs[call.func.id], call)
                if f is not None:
                    out[name] = f
    return out


def output_modules(path):
    """Modules built with output_layer_init_method / init_method in transformer.py."""
    text = Path(path).read_text()
    found = {}
    for mod in set(MODULES.values()):
        m = re.search(r"self\." + mod + r"\s*=\s*mpu\.\w+\((.*?)\n\s{8}\)", text, re.S)
        if m is None:
            raise ValueError(f"{mod} not found in {path}")
        kw = re.search(r"init_method\s*=\s*(\w+)", m.group(1)).group(1)
        found[mod] = kw
    return found


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def scales(src=SRC):
    neox = src / "gpt-neox-v1.0"
    defaults = neox_defaults(neox / "neox_args.py")
    stds = init_std_functions(neox / "init_functions.py")
    which = output_modules(neox / "transformer.py")
    models = {}
    for m in MODELS:
        cfg = read_config(src / "pythia" / f"pythia-{m}.yml")
        settings = {k: cfg.get(k, defaults[k]) for k in KEYS}
        from_default = sorted(k for k in KEYS if k not in cfg)
        args = Args(**settings)
        per_type = {}
        for t, mod in MODULES.items():
            method = settings[which[mod]]
            per_type[t] = dict(module=mod, method_arg=which[mod], method=method, std=stds[method](args))
        out_std = {per_type[t]["std"] for t in OUTPUT_TYPES}
        other_std = {v["std"] for t, v in per_type.items() if t not in OUTPUT_TYPES}
        if len(out_std) != 1 or len(other_std) != 1:
            raise ValueError(f"{m}: output or other matrices do not share one std")
        o, r = out_std.pop(), other_std.pop()
        models[m] = dict(settings=settings, from_neox_default=from_default, per_type=per_type,
                         output_std=o, other_std=r, output_to_other_ratio=o / r)
    return models


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.out.exists() and not a.force:
        raise SystemExit(f"refusing to overwrite {a.out}")
    files = sorted(p for p in SRC.rglob("*") if p.is_file() and p.suffix in (".py", ".yml"))
    res = dict(
        note=("Initialization std per matrix type, from the Pythia configs and GPT-NeoX v1.0 alone "
              "(metadata only; no weights read). output_to_other_ratio is the std of attention.dense and "
              "mlp.dense_4h_to_h over that of Q, K, V and mlp.dense_h_to_4h. Pythia-6.9B and 12B set no "
              "init method, so the GPT-NeoX defaults apply (Pythia README erratum, issue #135)."),
        recorded=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        sources={str(p.relative_to(ROOT)): sha256(p) for p in files},
        provenance=str((SRC / "SOURCES.md").relative_to(ROOT)),
        models=scales())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for m, v in res["models"].items():
        print(f"{m:>5}  other {v['other_std']:.4f}  output {v['output_std']:.4f}  ratio {v['output_to_other_ratio']:.3f}"
              f"  ({v['settings']['init_method']}/{v['settings']['output_layer_init_method']})")


if __name__ == "__main__":
    main()
