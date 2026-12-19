"""neuroevo-field: validate a recorded run and build the run JSON that the viewer reads.

    neuroevo-field validate RUN          # RUN is a run.json manifest or the folder that holds it
    neuroevo-field build RUN --out DIR   # writes DIR/<id>.json and its side files

The input format, the validation rules V1 to V23 and W1 to W5, the output format (version
1.1.0) and its invariants are specified in docs/run-format.md. The field is computed with
core.py through build_data.build_run, the code that builds the published runs, with the
dissertation defaults of every parameter unless the manifest overrides them.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import build_data

ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "schema" / "run.schema.json"
ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
READ_ARRAYS = ("populations", "fitnesses", "parent_index")
PERIODS = ("all", "early", "middle", "late")
MNIST_EXAMPLES = 3000


# ------------------------------------------------------------------------- issues
@dataclass
class Issue:
    rule: str  # V1 to V23 (errors) or W1 to W5 (warnings)
    message: str

    @property
    def severity(self):
        return "warning" if self.rule.startswith("W") else "error"

    def __str__(self):
        return f"{self.severity} {self.rule}: {self.message}"


def _order(issue):
    return (issue.rule[0] == "W", int(issue.rule[1:]))


@dataclass
class Checked:
    """Result of validate: the issues in rule order, and what build needs from a valid run."""
    manifest_path: Path
    issues: list = field(default_factory=list)
    manifest: dict | None = None
    data_path: Path | None = None
    arrays: dict = field(default_factory=dict)
    dataset: dict | None = None

    @property
    def errors(self):
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self):
        return [i for i in self.issues if i.severity == "warning"]


def _value(v):
    return json.dumps(v, ensure_ascii=False)


def _shape(shape):
    return " x ".join(str(n) for n in shape) if shape else "a scalar"


def _names(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ------------------------------------------------------------------ manifest fields
def _string(nonempty=True):
    return (lambda v: isinstance(v, str) and (bool(v) or not nonempty)), "a non-empty string" if nonempty else "a string"


def _integer(minimum):
    return (lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= minimum), f"an integer >= {minimum}"


def _one_of(*values):
    return (lambda v: any(v is x if isinstance(x, bool) else (v == x and not isinstance(v, bool)) for x in values),
            " or ".join(_value(x) if isinstance(x, bool) else str(x) for x in values))


_OBJECT = (lambda v: isinstance(v, dict)), "an object"
_LAYERS = (lambda v: isinstance(v, list) and len(v) >= 2
           and all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in v),
           "an array of at least 2 integers >= 1")

# (dotted path, required, (check, expected)); a child is checked only when its parent is a valid object.
FIELDS = [
    ("id", True, _string()),
    ("title", True, _string()),
    ("description", False, _string(nonempty=False)),
    ("data", True, _string()),
    ("task", False, _string()),
    ("algorithm", True, _OBJECT),
    ("algorithm.name", True, _string()),
    ("algorithm.config", False, _OBJECT),
    ("seed", True, _integer(0)),
    ("generations", False, _integer(1)),
    ("population_size", False, _integer(1)),
    ("fitness", True, _OBJECT),
    ("fitness.name", True, _string()),
    ("fitness.direction", True, _one_of("maximize", "minimize")),
    ("genome", True, _OBJECT),
    ("genome.kind", True, _one_of("real")),
    ("genome.dimension", True, _integer(1)),
    ("network", False, _OBJECT),
    ("network.layers", True, _LAYERS),
    ("network.activation", True, _one_of("tanh")),
    ("network.output", True, _one_of("logit", "softmax")),
    ("network.bias", True, _one_of(False)),
    ("network.input_scaling", True, _one_of("none", "fan_in")),
    ("dataset", False, _OBJECT),
    ("dataset.kind", True, _one_of("points2d", "mnist")),
    ("dataset.file", True, _string()),
    ("parameters", False, _OBJECT),
    ("record", False, _string()),
]


def _check_fields(manifest, name, issues):
    """V3, V4 and V5. Returns the set of dotted paths that are present and valid."""
    valid = set()
    for path, required, (check, expected) in FIELDS:
        parent, _, key = path.rpartition(".")
        if parent and parent not in valid:
            continue
        node = manifest
        for part in path.split(".")[:-1]:
            node = node[part]
        if key not in node:
            if required:
                issues.append(Issue("V3", f"{name}: missing required field {path}"))
            continue
        value = node[key]
        if not check(value):
            issues.append(Issue("V4", f"{name}: {path} must be {expected}, got {_value(value)}"))
        elif path == "id" and not re.fullmatch(ID_PATTERN, value):
            issues.append(Issue("V5", f"{name}: id must match {ID_PATTERN}, got {value}"))
        else:
            valid.add(path)
    return valid


def renderable(network):
    """The viewer feature that a valid network block enables: "points2d" for [2, 16, 1] with tanh,
    logit and no input scaling, "mnist" for [784, h, 10] with h 4 or 16, tanh, softmax and fan_in
    scaling, and None for any other architecture (docs/run-format.md, section 2.2)."""
    if not network:
        return None
    layers, act, out, scaling = (network.get(k) for k in ("layers", "activation", "output", "input_scaling"))
    if network.get("bias") is not False or act != "tanh":
        return None
    if layers == [2, 16, 1] and out == "logit" and scaling == "none":
        return "points2d"
    if len(layers) == 3 and layers[0] == 784 and layers[1] in (4, 16) and layers[2] == 10 \
            and out == "softmax" and scaling == "fan_in":
        return "mnist"
    return None


# ---------------------------------------------------------------------- parameters
def _schema():
    return json.loads(SCHEMA_PATH.read_text())


def _expected(leaf):
    if "enum" in leaf:
        return " or ".join(_value(v) if isinstance(v, bool) else str(v) for v in leaf["enum"])
    kind = {"integer": "an integer", "number": "a number", "string": "a string"}[leaf["type"]]
    bounds = [f"{op} {leaf[k]}" for k, op in (("minimum", ">="), ("exclusiveMinimum", ">"), ("maximum", "<="))
              if k in leaf]
    return " ".join([kind, " and ".join(bounds)]) if bounds else kind


def _leaf_ok(value, leaf):
    if isinstance(value, bool):
        return False
    if "enum" in leaf:
        return value in leaf["enum"]
    if leaf["type"] == "string":
        return isinstance(value, str)
    if not isinstance(value, int if leaf["type"] == "integer" else (int, float)):
        return False
    return (value >= leaf.get("minimum", value) and value <= leaf.get("maximum", value)
            and ("exclusiveMinimum" not in leaf or value > leaf["exclusiveMinimum"]))


def _check_parameters(overrides, name, issues):
    """V23 for the overrides that do not depend on the arrays. The window spans and the bootstrap
    seed are derived from the run; they are checked by _check_derived once T is known."""
    params = _schema()["$defs"]["parameters"]

    def bad(path, expected, value):
        issues.append(Issue("V23", f"{name}: parameters.{path} must be {expected}, got {value}"))

    for block, values in overrides.items():
        spec = params["properties"].get(block)
        if spec is None:
            bad(block, "one of the keys " + _names(params["properties"]), "an unknown key")
            continue
        if not isinstance(values, dict):
            bad(block, "an object", _value(values))
            continue
        if block == "decimals":
            known = spec["required"]
            for key, value in values.items():
                if key not in known:
                    bad(f"decimals.{key}", "one of the keys " + _names(known), "an unknown key")
                elif not _leaf_ok(value, spec["additionalProperties"]):
                    bad(f"decimals.{key}", _expected(spec["additionalProperties"]), _value(value))
            # best_fitness[g] must equal the best exported fitness of generation g (section 4.6)
            fit, best = ({**build_data.DECIMALS, **values}[k] for k in ("fitness", "best_fitness"))
            if fit != best and all(_leaf_ok(v, spec["additionalProperties"]) for v in (fit, best)):
                key, other = ("fitness", "best_fitness") if "fitness" in values else ("best_fitness", "fitness")
                bad(f"decimals.{key}", f"equal to decimals.{other} = {values.get(other, build_data.DECIMALS[other])}",
                    _value(values[key]))
            continue
        for key, value in values.items():
            path = f"{block}.{key}"
            if (block, key) in (("stability", "seed"), ("field", "windows")):
                continue
            leaf = spec["properties"].get(key)
            if leaf is None:
                bad(path, "one of the keys " + _names(spec["properties"]), "an unknown key")
            elif not _leaf_ok(value, leaf):
                bad(path, _expected(leaf), _value(value))
        windows = values.get("windows") if block == "field" else None
        if windows is not None:
            if not isinstance(windows, dict):
                bad("field.windows", "an object", _value(windows))
            else:
                for key, value in windows.items():
                    if key == "rule":
                        if value != "thirds_earliest_first":
                            bad("field.windows.rule", "thirds_earliest_first", _value(value))
                    elif key not in PERIODS:
                        bad(f"field.windows.{key}", "one of the keys rule, " + _names(PERIODS), "an unknown key")


def _check_derived(overrides, seed, T, name, issues):
    """V23 for the derived values: an override may only repeat them."""
    st = overrides.get("stability")
    if isinstance(st, dict) and "seed" in st and isinstance(seed, int):
        base = st.get("seed_base", build_data.core.BOOTSTRAP_RANDOM_STATE)
        if isinstance(base, int) and st["seed"] != base + seed:
            issues.append(Issue("V23", f"{name}: parameters.stability.seed must be seed_base + seed = {base + seed}, "
                                       f"got {_value(st['seed'])}"))
    windows = overrides.get("field", {}).get("windows") if isinstance(overrides.get("field"), dict) else None
    if isinstance(windows, dict) and T is not None and T >= 4:
        spans = build_data.parameters(T - 1, 0)["field"]["windows"]
        for key in PERIODS:
            if key in windows and windows[key] != spans[key]:
                issues.append(Issue("V23", f"{name}: parameters.field.windows.{key} must be {spans[key]}, the span "
                                           f"of the rule thirds_earliest_first, got {_value(windows[key])}"))


# -------------------------------------------------------------------------- arrays
def _load_npz(path, file, issues):
    """The archive as a dict-like NpzFile, or None after V6 or V7."""
    if not path.is_file():
        issues.append(Issue("V6", f"{file}: file not found"))
        return None
    try:
        npz = np.load(path, allow_pickle=False)
    except Exception:
        npz = None
    if not isinstance(npz, np.lib.npyio.NpzFile):
        issues.append(Issue("V7", f"{file}: not a readable NPZ archive without pickled objects"))
        return None
    return npz


def _read(npz, names, file, issues):
    """The named arrays of the archive that exist, or None after V7."""
    try:
        return {k: np.asarray(npz[k]) for k in names if k in npz.files}
    except Exception:
        issues.append(Issue("V7", f"{file}: not a readable NPZ archive without pickled objects"))
        return None


def _first(mask):
    return tuple(int(i) for i in np.argwhere(mask)[0])


def _check_arrays(npz, file, manifest, valid, name, issues):
    """V8 to V18 and W3. Returns the arrays that passed, and T when it is known."""
    arrays = _read(npz, READ_ARRAYS, file, issues)
    if arrays is None:
        return {}, None
    unused = [k for k in npz.files if k not in READ_ARRAYS]
    if unused:
        issues.append(Issue("W3", f"{file}: arrays {_names(unused)} are not used by version 1 and are ignored"))
    for key in ("populations", "fitnesses"):
        if key not in arrays:
            issues.append(Issue("V8", f"{file}: missing required array {key}"))
        elif not np.issubdtype(arrays[key].dtype, np.floating):
            issues.append(Issue("V9", f"{file}: {key} must be a floating-point array, got {arrays[key].dtype}"))
            del arrays[key]
    pops, fit = arrays.get("populations"), arrays.get("fitnesses")
    T = N = None
    if pops is not None and pops.ndim != 3:
        issues.append(Issue("V10", f"{file}: populations must have shape T x N x d, got {_shape(pops.shape)}"))
        pops = None
    if pops is not None:
        T, N, d = pops.shape
        if fit is not None and fit.shape != (T, N):
            issues.append(Issue("V11", f"{file}: fitnesses must have shape {T} x {N}, got {_shape(fit.shape)}"))
            fit = None
    for key, a in (("populations", pops), ("fitnesses", fit)):
        if a is not None and a.size and a.ndim >= 2:
            bad = ~np.isfinite(a)
            if bad.any():
                g, i = _first(bad.any(axis=-1) if key == "populations" else bad)
                issues.append(Issue("V12", f"{file}: {key} contains {int(bad.sum())} non-finite values, "
                                           f"the first at generation {g}, individual {i}"))
    if pops is not None:
        if T < 4:
            issues.append(Issue("V13", f"{file}: T = {T} generations; at least 4 (3 transitions) are needed for the "
                                       "early, middle and late periods"))
        if N < 2:
            issues.append(Issue("V14", f"{file}: N = {N} individuals per generation; at least 2 are needed"))
        k = _n_neighbors(manifest, valid)
        if T * N <= k:
            issues.append(Issue("V15", f"{file}: T x N = {T * N} points; UMAP with n_neighbors = {k} needs more than {k}"))
        declared = {"genome.dimension": ("d", d), "generations": ("T", T), "population_size": ("N", N)}
        for path, (symbol, actual) in declared.items():
            if path not in valid:
                continue
            value = manifest["genome"]["dimension"] if path == "genome.dimension" else manifest[path]
            if value != actual:
                issues.append(Issue("V16", f"{name}: {path} is {value}, but populations has {symbol} = {actual}"))
    parent = arrays.get("parent_index")
    if parent is not None and pops is not None:
        if not np.issubdtype(parent.dtype, np.integer) or parent.shape != (T, N):
            issues.append(Issue("V17", f"{file}: parent_index must be an integer array of shape {T} x {N}, "
                                       f"got {parent.dtype} {_shape(parent.shape)}"))
        else:
            bad = parent < 0
            bad[0] = parent[0] != -1
            bad[1:] |= parent[1:] >= N
            if bad.any():
                g, i = _first(bad)
                issues.append(Issue("V18", f"{file}: parent_index must be -1 in generation 0 and in [0, {N}) "
                                           f"afterwards; the first violation is at generation {g}, individual {i}"))
    elif parent is not None:
        del arrays["parent_index"]
    return {"populations": pops, "fitnesses": fit, **({"parent_index": parent} if parent is not None else {})}, T


def _n_neighbors(manifest, valid):
    umap = manifest.get("parameters", {}).get("umap", {}) if "parameters" in valid else {}
    k = umap.get("n_neighbors") if isinstance(umap, dict) else None
    return k if isinstance(k, int) and not isinstance(k, bool) and k >= 2 else 15


def _check_dataset(manifest, base, valid, name, issues):
    """V6, V7 and V20 to V22 for the dataset file. Returns X and y when they are valid."""
    if "dataset.file" not in valid:
        return None
    file = manifest["dataset"]["file"]
    npz = _load_npz(base / file, file, issues)
    if npz is None:
        return None
    with npz:
        arrays = _read(npz, ("X", "y"), file, issues)
    if arrays is None:
        return None
    X, y = arrays.get("X"), arrays.get("y")
    if X is None or y is None or X.ndim < 1 or y.ndim < 1 or len(X) != len(y):
        issues.append(Issue("V20", f"{file}: a dataset needs arrays X and y with the same number of rows"))
        return None
    kind = manifest["dataset"].get("kind") if "dataset.kind" in valid else None
    if kind == "points2d":
        ok = (X.ndim == 2 and X.shape[1] == 2 and np.issubdtype(X.dtype, np.floating) and y.ndim == 1
              and np.isin(y, (0, 1)).all())
        if not ok:
            issues.append(Issue("V21", f"{file}: a points2d dataset needs X of shape M x 2 and labels 0 and 1 in y"))
            return None
    elif kind == "mnist":
        ok = (X.dtype == np.uint8 and X.shape == (MNIST_EXAMPLES, 784) and y.dtype == np.uint8
              and y.shape == (MNIST_EXAMPLES,) and (y <= 9).all())
        if not ok:
            issues.append(Issue("V22", f"{file}: an mnist dataset needs X of type uint8 and shape 3000 x 784 and "
                                       "labels 0 to 9 in y of type uint8"))
            return None
    else:
        return None
    return {"X": X, "y": y}


def _periods(manifest, T, valid, data, issues):
    """W1 and W2, with the thresholds of the parameters used."""
    if T is None or T < 4:
        return
    try:
        params = build_data.parameters(T - 1, 0, manifest.get("parameters") if "parameters" in valid else None)
        k = max(int(params["field"]["min_transitions"]), int(params["stability"]["min_window_transitions"]))
    except (TypeError, ValueError, KeyError, AttributeError):
        k = 5
    spans = build_data.windows_for(T - 1)
    if T - 1 < k:
        issues.append(Issue("W1", f"{data}: T = {T}; no window has the {k} transitions that eligibility and the "
                                  "stability test need, so no cell can be eligible or stable"))
        return
    short = [p for p in PERIODS[1:] if spans[p][1] - spans[p][0] < k]
    if short:
        issues.append(Issue("W2", f"{data}: T = {T}; the periods {_names(short)} have fewer than {k} transitions and "
                                  "cannot have eligible or stable cells"))


# ------------------------------------------------------------------------ validate
def manifest_file(path):
    path = Path(path)
    return path / "run.json" if path.is_dir() else path


def validate(path) -> Checked:
    """Apply rules V1 to V23 and W1 to W5 of docs/run-format.md to a recorded run."""
    mpath = manifest_file(path)
    out = Checked(mpath)
    issues = out.issues
    name = mpath.name
    if not mpath.is_file():
        issues.append(Issue("V6", f"{path}: file not found"))
        return out
    try:
        manifest = json.loads(mpath.read_bytes().decode("utf-8"))
        detail = None if isinstance(manifest, dict) else f"got {type(manifest).__name__}"
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        detail = str(e)
    if detail is not None:
        issues.append(Issue("V1", f"{name}: not a JSON object ({detail})"))
        return out
    version = manifest.get("schema_version")
    if version is None:
        issues.append(Issue("V3", f"{name}: missing required field schema_version"))
    elif not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        issues.append(Issue("V4", f"{name}: schema_version must be a string MAJOR.MINOR.PATCH, got {_value(version)}"))
    elif version.split(".")[0] != "1":
        issues.append(Issue("V2", f"{name}: schema_version {version} is not supported; this tool reads major version 1"))
        return out
    valid = _check_fields(manifest, name, issues)
    if "parameters" in valid:
        _check_parameters(manifest["parameters"], name, issues)
    base = mpath.parent
    T = None
    if "data" in valid:
        data = manifest["data"]
        out.data_path = base / data
        npz = _load_npz(out.data_path, data, issues)
        if npz is not None:
            with npz:
                out.arrays, T = _check_arrays(npz, data, manifest, valid, name, issues)
            _periods(manifest, T, valid, data, issues)
    pops = out.arrays.get("populations")
    if "parameters" in valid:
        _check_derived(manifest["parameters"], manifest.get("seed"), T, name, issues)
    network = manifest.get("network") if {"network.layers", "network.activation", "network.output",
                                          "network.bias", "network.input_scaling"} <= valid else None
    if network is not None and pops is not None:
        layers = network["layers"]
        count = sum(a * b for a, b in zip(layers, layers[1:], strict=False))
        if count != pops.shape[2]:
            issues.append(Issue("V19", f"{name}: network.layers {_value(layers)} imply {count} weights without biases, "
                                       f"but d = {pops.shape[2]}"))
            network = None
    if network is not None and renderable(network) is None:
        issues.append(Issue("W4", f"{name}: the viewer renders the networks [2, 16, 1] and [784, h, 10] only; the "
                                  "network block is kept, but no network feature is shown"))
    out.dataset = _check_dataset(manifest, base, valid, name, issues)
    if "dataset.kind" in valid and renderable(network) != manifest["dataset"]["kind"]:
        issues.append(Issue("W5", f"{name}: the dataset block needs a network block of a matching architecture to "
                                  "enable a feature"))
    out.manifest = manifest
    issues.sort(key=_order)
    return out


# ----------------------------------------------------------------- output checks
def schema_errors(run, limit=50):
    """Errors of a run JSON against schema/run.schema.json (JSON Schema draft 2020-12)."""
    import jsonschema

    validator = jsonschema.Draft202012Validator(_schema())
    out = []
    for error in validator.iter_errors(run):
        out.append(f"{error.json_path}: {error.message}")
        if len(out) >= limit:
            break
    return out


def invariant_errors(run):
    """The invariants of docs/run-format.md, section 4.6, which JSON Schema cannot express."""
    out = []
    T, N, G = run["T"], run["N"], run["grid"]
    lengths = {"z": 2 * T * N, "hex": 2 * T * N, "fitness_rank": T * N, "fitness": T * N, "parent": T * N,
               "wq": 2 * T * N, "best_fitness": T, "mean_fitness": T, "xc": G, "yc": G,
               "edges_x": G + 1, "edges_y": G + 1}
    out += [f"{k}: length {len(run[k])}, expected {n}" for k, n in lengths.items() if k in run and len(run[k]) != n]
    spans = build_data.windows_for(T - 1)
    params = run.get("parameters", {})
    min_count = params.get("field", {}).get("min_count", 10)
    min_nt = params.get("field", {}).get("min_transitions", 5)
    for name in PERIODS:
        w, span = run["windows"][name], spans[name] or (0, T - 1)
        out += [f"windows.{name}.{k}: length {len(a)}, expected {G * G}" for k, a in w.items() if len(a) != G * G]
        if sum(w["count"]) != N * (span[1] - span[0]):
            out.append(f"windows.{name}: {sum(w['count'])} displacements, expected {N * (span[1] - span[0])}")
        for k in range(min(G * G, *(len(a) for a in w.values()))):
            c, nt, tier = w["count"][k], w["n_trans"][k], w["tier"][k]
            if (c > 0) != (tier >= 1) or (c >= min_count and nt >= min_nt) != (tier >= 2):
                out.append(f"windows.{name}: tier of cell {k} disagrees with its counts")
            if (c > 0) != (w["u"][k] is not None) or (c > 0) != (w["v"][k] is not None):
                out.append(f"windows.{name}: u and v of cell {k} must be null exactly when count is 0")
        counts = {key: sum(t >= level for t in w["tier"])
                  for level, key in enumerate(("supported_cells", "eligible_cells", "stable_cells"), 1)}
        if name == "all":
            out += [f"summary.{k} disagrees with the tiers" for k, v in counts.items() if run["summary"][k] != v]
        if "by_window" in run["summary"] and run["summary"]["by_window"][name] != counts:
            out.append(f"summary.by_window.{name} disagrees with the tiers")
        if params and params["field"]["windows"][name] != list(span):
            out.append(f"parameters.field.windows.{name} is not {list(span)}")
    n = run["flow"]["n"]
    out += [f"flow.{k}: length {len(run['flow'][k])}, expected {n}" for k in ("gx", "gy") if len(run["flow"][k]) != n]
    for name in PERIODS:
        f = run["flow"]["fields"][name]
        out += [f"flow.fields.{name}.{k}: length {len(a)}, expected {n * n}" for k, a in f.items() if len(a) != n * n]
    if "parent" in run:
        if any(p != -1 for p in run["parent"][:N]) or any(not 0 <= p < N for p in run["parent"][N:]):
            out.append("parent: generation 0 must be -1 and later generations in [0, N)")
    run_block = run.get("run", {})
    if "data" in run_block or "file" in run_block.get("dataset", {}):
        out.append("run must not carry the paths of the manifest")
    if "fitness" in run and len(run["fitness"]) == T * N:
        out += _fitness_order(run, run_block.get("fitness", {}).get("direction", "maximize"))
    if params:
        if params["field"]["grid"] != G or params["flow"]["n"] != n:
            out.append("parameters disagree with grid or flow.n")
        st = params["stability"]
        if st["seed"] != st["seed_base"] + run["seed"]:
            out.append("parameters.stability.seed is not seed_base + seed")
    return out


def _fitness_order(run, direction):
    """best_fitness and fitness_rank follow the direction; fitness keeps the recorded values."""
    T, N, fit, rank = run["T"], run["N"], run["fitness"], run["fitness_rank"]
    best = max if direction == "maximize" else min
    out = [f"best_fitness[{g}] is not the best fitness of generation {g}"
           for g in range(T) if run["best_fitness"][g] != best(fit[g * N:(g + 1) * N])]
    sign = 1 if direction == "maximize" else -1
    groups = {}
    for k in range(T * N):
        groups.setdefault(sign * fit[k], []).append(rank[k])
    highest = None
    for value in sorted(groups):  # from the worst fitness to the best
        if highest is not None and min(groups[value]) < highest:
            return out + ["fitness_rank is lower for a strictly better fitness"]
        highest = max(groups[value]) if highest is None else max(highest, max(groups[value]))
    return out


def validate_output(run):
    """Schema errors of a run JSON, then, when there are none, its invariant errors."""
    errors = schema_errors(run)
    return errors or invariant_errors(run)


# --------------------------------------------------------------------------- build
def build(checked: Checked):
    """The run JSON of a validated run and its side files ({base name: bytes}), validated
    against the schema and the invariants. Raises ValueError when the output is invalid."""
    if checked.errors:
        raise ValueError("the run has validation errors")
    manifest, arrays = checked.manifest, checked.arrays
    pops32 = np.asarray(arrays["populations"], dtype=np.float32)
    pops, fit = arrays["populations"].astype(float), arrays["fitnesses"].astype(float)
    run, record = build_data.run_block(manifest)
    params = build_data.parameters(pops.shape[0] - 1, manifest["seed"], manifest.get("parameters"))
    out = build_data.build_run(
        pops, fit, task=manifest.get("task", manifest["id"]), algo=manifest["algorithm"]["name"],
        seed=manifest["seed"], source=checked.data_path, params=params,
        direction=manifest["fitness"]["direction"], record=record, run=run, manifest=checked.manifest_path)
    out["fitness"] = build_data.nn(arrays["fitnesses"], params["decimals"]["fitness"])
    if "parent_index" in arrays:
        out["parent"] = arrays["parent_index"].astype(int).ravel().tolist()
    rid, files, blobs = manifest["id"], {}, {}
    feature = renderable(manifest.get("network"))
    dataset = checked.dataset if feature and manifest.get("dataset", {}).get("kind") == feature else None
    if feature == "points2d":
        files["weights"] = f"{rid}.w.bin"
        blobs[files["weights"]], out["wscale"] = build_data.int16_weights(pops32)
        if dataset is not None:
            files["dataset"] = f"{rid}.data.json"
            blobs[files["dataset"]] = build_data.dataset_json(dataset["X"], dataset["y"]).encode()
    elif feature == "mnist":
        out["hid"] = manifest["network"]["layers"][1]
        files["weights_int8"] = f"{rid}.w8.bin"
        blobs[files["weights_int8"]], out["wq"] = build_data.int8_weights(pops32, out["hid"])
        if dataset is not None:
            files["mnist"] = f"{rid}.mnist.bin"
            blobs[files["mnist"]] = build_data.mnist_bytes(dataset["X"], dataset["y"])
    out["files"] = files
    out = json.loads(json.dumps(out))
    errors = validate_output(out)
    if errors:
        raise ValueError("the output does not satisfy schema/run.schema.json and its invariants:\n  "
                         + "\n  ".join(errors))
    return out, blobs


# ----------------------------------------------------------------------------- CLI
def _report(checked, stream):
    for issue in checked.issues:
        print(f"{issue}", file=stream)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="neuroevo-field", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check a recorded run against rules V1 to V23 and W1 to W5")
    v.add_argument("run", type=Path, help="run.json manifest, or the folder that holds it")
    b = sub.add_parser("build", help="validate a recorded run and write its run JSON and side files")
    b.add_argument("run", type=Path, help="run.json manifest, or the folder that holds it")
    b.add_argument("--out", type=Path, required=True, help="output folder of <id>.json and its side files")
    args = ap.parse_args(argv)

    checked = validate(args.run)
    _report(checked, sys.stderr)
    errors, warnings = len(checked.errors), len(checked.warnings)
    if errors:
        print(f"{checked.manifest_path}: {errors} error(s), {warnings} warning(s)", file=sys.stderr)
        return 1
    if args.command == "validate":
        print(f"{checked.manifest_path}: valid, {warnings} warning(s)")
        return 0
    try:
        out, blobs = build(checked)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{checked.manifest['id']}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    for name, data in blobs.items():
        (args.out / name).write_bytes(data)
    print(path)
    for name in blobs:
        print(args.out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
