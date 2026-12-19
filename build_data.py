"""Precompute every run shown by the static viewer (site/data/*.json).

Inputs are the recorded populations of the dissertation (the run bundle of
https://github.com/zzFernando/beyond-fitness-curves, Zenodo 10.5281/zenodo.24443810).
Point RUNS at the extracted `runs/` directory, or pass --runs DIR.

Each run: recorded populations -> joint UMAP -> uniform OT between consecutive generations ->
midpoint-anchored field on a 22 x 22 grid (see core.py). Run with `pixi run build-data`.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import core

RUNS = Path(os.environ.get("RUNS", Path.home() / "beyond-fitness-curves" / "runs"))
TASKS = ["moons", "blobs", "circles", "mnist", "mnist-h4"]
SEEDS = [42, 7, 123]
ALGOS = {"ga": "simple_ga_tuned", "openes": "open_es", "cma": "cma_es", "sepcma": "sep_cma_es"}
GRID = 22
OUT = Path(__file__).parent / "site" / "data"
WEIGHTS = Path(__file__).parent / "weights"  # large per-individual MNIST weights, not in git or in dist
SCHEMA_VERSION = "1.1.0"  # docs/run-format.md, section 4.5
RECORD = "10.5281/zenodo.24443810"  # Zenodo record of the run bundle
UMAP_SEED = 42
FLOW_N = 32
# Field, stability and decluttering parameters passed to core.py; they equal its defaults,
# which are those of the dissertation (tests/test_build_data.py checks both).
MIN_COUNT, MIN_TRANSITIONS = 10, 5
N_BOOT, BLOCK = 500, 5
MARKER_FRAC = 0.0105
# Decimal places of every exported array or value (parameters.decimals). z carries 6 decimals
# so that the counts and tiers of all four periods of the 63 published runs are reproduced when
# the field is recomputed from the exported z; with 3 decimals, 181 of their 252 periods were not.
DECIMALS = {
    "z": 6, "hex": 3, "fitness_rank": 3, "best_fitness": 4, "mean_fitness": 4, "fitness": 4,
    "xc": 3, "yc": 3, "edges_x": 3, "edges_y": 3,
    "windows.u": 4, "windows.v": 4, "windows.disp": 3,
    "flow.gx": 3, "flow.gy": 3, "flow.bandwidth": 3, "flow.fields.u": 4, "flow.fields.v": 4, "flow.fields.s": 3,
    "summary": 3,
}


def run_file(task, algo, seed):
    """Name of the recorded run for a viewer id: task, algorithm key, seed."""
    if algo in ("ga-low", "ga-high"):  # mutation-diagnostic discovery blocks, Make Moons only
        level = algo.split("-")[1]
        return RUNS / f"mutation_diagnostic_moons_discovery_{level}_data{seed}_search{seed}.npz"
    stem = {"mnist": "mnist", "mnist-h4": "mnist_h4"}.get(task, task)
    return RUNS / f"{stem}_{ALGOS[algo]}_seed{seed}.npz"


def task_algos(task):
    """Algorithms with a recorded run: full CMA-ES does not fit MNIST h16 (12,704 weights)."""
    algos = list(ALGOS)
    if task == "mnist":
        algos.remove("cma")
    if task == "moons":
        algos += ["ga-low", "ga-high"]
    return algos


def run_index():
    return [
        {"id": f"{task}_{algo}_{seed}", "task": task, "algo": algo, "seed": seed}
        for task in TASKS for algo in task_algos(task) for seed in SEEDS
    ]


def nn(a, nd=3):
    a = np.asarray(a, dtype=float)
    return [None if not np.isfinite(x) else round(float(x), nd) for x in a.ravel()]


def windows_for(n_tr: int):
    if n_tr < 3:
        raise ValueError(f"Need at least 3 transitions for early/middle/late windows, got {n_tr}")
    q, r = divmod(n_tr, 3)
    e = q + (1 if r > 0 else 0)
    m = q + (1 if r > 1 else 0)
    return {"all": None, "early": (0, e), "middle": (e, e + m), "late": (e + m, n_tr)}


WINDOWS = windows_for(79)


def field_json(f, decimals=DECIMALS):
    return {"count": f.count.astype(int).ravel().tolist(), "n_trans": f.n_trans.ravel().tolist(),
            "u": nn(f.u, decimals["windows.u"]), "v": nn(f.v, decimals["windows.v"]),
            "disp": nn(f.disp, decimals["windows.disp"]), "tier": f.tier.astype(int).ravel().tolist()}


def cell_counts(tier):
    """Supported, eligible and stable cells of one period: cells of tier >= 1, 2 and 3."""
    tier = np.asarray(tier)
    return {"supported_cells": int((tier >= 1).sum()), "eligible_cells": int((tier >= 2).sum()),
            "stable_cells": int((tier >= 3).sum())}


def default_parameters():
    """The dissertation default of every pipeline parameter (docs/run-format.md, section 4.5),
    without the values derived from a run: the window spans and the bootstrap seed."""
    return {
        "umap": {"n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean", "random_state": UMAP_SEED,
                 "input": "raw_weights"},
        "transport": {"coupling": "uniform_assignment", "cost": "sqeuclidean", "space": "umap",
                      "order": "lexicographic_xy"},
        "field": {"grid": GRID, "anchor": "midpoint", "extent": "umap_bounding_box",
                  "min_count": MIN_COUNT, "min_transitions": MIN_TRANSITIONS,
                  "windows": {"rule": "thirds_earliest_first"}},
        "stability": {"method": "circular_block_bootstrap", "n_boot": N_BOOT,
                      "block": BLOCK, "seed_base": core.BOOTSTRAP_RANDOM_STATE,
                      "seed": None, "min_window_transitions": 5, "lower_percentile": 2.5,
                      "same_sign_fraction": 0.95, "angle_percentile": 95, "max_angle_deg": 45},
        "declutter": {"method": "hex_lattice_densest_first",
                      "marker_frac": MARKER_FRAC, "density_neighbours": 12},
        "flow": {"n": FLOW_N, "bandwidth_cells": 1.35, "bandwidth_grid": GRID, "space": "hex"},
        "fitness_rank": {"scope": "run", "ties": "average"},
        "decimals": dict(DECIMALS),
    }


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def parameters(n_transitions, seed, overrides=None):
    """Every pipeline parameter used for a run (docs/run-format.md, section 4.5): the defaults,
    replaced by the overrides of a manifest where it gives them, and the values derived from
    the run (window spans and bootstrap seed). The overrides are assumed to be validated."""
    params = default_parameters()
    _merge(params, json.loads(json.dumps(overrides or {})))
    spans = {name: [0, n_transitions] if span is None else list(span)
             for name, span in windows_for(n_transitions).items()}
    params["field"]["windows"] = {"rule": params["field"]["windows"]["rule"], **spans}
    params["stability"]["seed"] = params["stability"]["seed_base"] + seed
    return params


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@functools.cache
def generator():
    """Name, version and commit of this repository, from git when it is available. The version
    is `git describe` of the latest v* tag, with the commit distance and a -dirty suffix when
    the checkout differs from the tag."""
    def git(*args):
        try:
            out = subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip() or None

    version = git("describe", "--tags", "--match", "v*", "--dirty")
    info = {"name": "neuroevo-vis", "version": version.removeprefix("v") if version else "unknown"}
    commit = git("rev-parse", "HEAD")
    if commit:
        info["commit"] = commit
    return info


def software():
    return {"python": platform.python_version(),
            **{name: metadata.version(name) for name in ("numpy", "scipy", "umap-learn", "numba")}}


def provenance(source, record=None, manifest=None, gen=None):
    """What produced a run JSON: generator, library versions and the hashed input files."""
    source = Path(source)
    inp = {"file": source.name, "sha256": sha256(source)}
    if manifest is not None:
        inp["manifest_sha256"] = sha256(manifest)
    if record is not None:
        inp["record"] = record
    return {"generator": dict(gen or generator()), "software": software(), "input": inp}


def run_block(manifest):
    """The run block of a validated manifest: its metadata without paths. Returns the block and
    the manifest's record, which belongs in provenance.input.record."""
    keys = ("id", "title", "description", "task", "algorithm", "seed", "fitness", "genome", "network", "dataset")
    block = {k: json.loads(json.dumps(manifest[k])) for k in keys if k in manifest}
    if "dataset" in block:
        block["dataset"].pop("file", None)
    return block, manifest.get("record")


def int16_weights(pops):
    """Weights of a 2 -> 16 -> 1 network as little-endian int16 with one scale for the run: the
    largest absolute weight divided by 32767, or 1 when every weight is 0."""
    pops = np.asarray(pops, dtype=np.float32)
    scale = float(np.abs(pops).max()) / 32767.0
    if scale == 0:
        scale = 1.0
    return np.round(pops.ravel() / scale).astype("<i2").tobytes(), scale


def int8_weights(pops, hid):
    """Weights of a 784 -> hid -> 10 network as int8 with one scale for each layer of each
    individual (the largest absolute weight divided by 127, or 1 when the layer is 0). Returns
    the bytes and wq, the scales of layer 1 and layer 2 of each individual."""
    pops = np.asarray(pops, dtype=np.float32)
    w1, w2 = pops[..., : 784 * hid], pops[..., 784 * hid :]
    s1 = np.abs(w1).max(-1) / 127.0
    s2 = np.abs(w2).max(-1) / 127.0
    s1[s1 == 0] = 1.0
    s2[s2 == 0] = 1.0
    q = np.concatenate([np.round(w1 / s1[..., None]), np.round(w2 / s2[..., None])], -1).astype(np.int8)
    wq = [round(float(v), 7) if v >= 1e-3 else float(f"{v:.7g}") for v in np.stack([s1, s2], -1).ravel()]
    return q.reshape(-1, pops.shape[-1]).tobytes(), wq


def dataset_json(X, y):
    """The 2D dataset of the decision map, coordinates rounded to 3 decimals."""
    return json.dumps({"X": nn(X, 3), "y": np.asarray(y).astype(int).tolist()}, separators=(",", ":"))


def mnist_bytes(X, y):
    """An MNIST subset as raw bytes: per-pixel mean and std (float32, a std of 0 replaced by 1),
    labels (uint8), pixels (uint8)."""
    sub = np.asarray(X).astype(np.float32)
    mean, std = sub.mean(0), sub.std(0)
    std[std == 0] = 1.0
    return (mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
            + np.asarray(y).astype(np.uint8).tobytes() + sub.astype(np.uint8).tobytes())


def export_mnist_data(seed):
    """The 3,000-example training subset the MNIST fitness is computed on, as raw bytes:
    per-pixel mean and std (float32), labels (uint8), pixels (uint8). Same sampling as the
    run generator (numpy default_rng(seed) choice without replacement)."""
    path = OUT / f"mnist_data_{seed}.bin"
    if path.exists():
        return
    sys.path.insert(0, str(RUNS.parent / "src"))
    from mnist_raw import load_mnist_raw

    X, y = load_mnist_raw()
    idx = np.random.default_rng(seed).choice(len(X), size=3000, replace=False)
    path.write_bytes(mnist_bytes(X[idx], y[idx]))


def _check_weight_dim(dim):
    if dim not in (48, 3176, 12704):
        raise ValueError(f"Unsupported weight dimension: {dim}")


def export_extras(task, algo, seed, name, d=None, rec=None):
    """Export fitness, recorded parents (SimpleGA only), datasets, and quantized weights.

    The 2D tasks use int16 weights (<id>.w.bin). MNIST uses int8 weights (<id>.w8.bin)
    with a scale for each layer of each individual.
    """
    if rec is None:
        rec = np.load(run_file(task, algo, seed))
    pops = rec["populations"].astype(np.float32)
    dim = pops.shape[-1]
    _check_weight_dim(dim)
    extras = {"fitness": nn(rec["fitnesses"], DECIMALS["fitness"])}
    files = {}
    if dim != 48:
        hid = 16 if dim == 12704 else 4
        # int8 per individual and per layer; the browser reads one individual with a byte-range request
        data, wq = int8_weights(pops, hid)
        WEIGHTS.mkdir(exist_ok=True)
        (WEIGHTS / f"{name}.w8.bin").write_bytes(data)
        files["weights_int8"] = f"{name}.w8.bin"
        extras["hid"] = hid
        extras["wq"] = wq
        export_mnist_data(seed)
        if (OUT / f"mnist_data_{seed}.bin").exists():
            files["mnist"] = f"mnist_data_{seed}.bin"
    if dim == 48:  # The 2D tasks use one scale for the run and an int16 file.
        data, scale = int16_weights(pops)
        (OUT / f"{name}.w.bin").write_bytes(data)
        files["weights"] = f"{name}.w.bin"
        extras["wscale"] = scale
    if algo.startswith("ga"):
        extras["parent"] = rec["parent_index"].astype(int).ravel().tolist()
    dpath = OUT / f"data_{task}_{seed}.json"
    if dim == 48 and not dpath.exists():
        ds = np.load(RUNS / f"{task}_data_seed{seed}.npz")
        dpath.write_text(dataset_json(ds["X"], ds["y"]))
    if dim == 48 and dpath.exists():
        files["dataset"] = dpath.name
    extras["files"] = files
    if d is not None:
        d.update(extras)
        return d
    p = OUT / f"{name}.json"
    data = json.loads(p.read_text()); data.update(extras)
    p.write_text(json.dumps(data, separators=(",", ":")))


def fitness_rank(fit, direction="maximize", ties="average"):
    """Rank of each fitness over the whole run, scaled to [0, 1], from 0 for the worst to 1
    for the best fitness according to the direction.

    With ties "average", equal fitness values receive the mean of the ranks they occupy, so the
    rank of an individual does not depend on the storage order of the population. With ties
    "ordinal" (data-v1), equal values are ordered by numpy.argsort.
    """
    fit = np.asarray(fit, dtype=float).ravel()
    better = fit if _sign(direction) > 0 else -fit
    if ties == "ordinal":
        return better.argsort().argsort() / max(fit.size - 1, 1)
    if ties != "average":
        raise ValueError(f"fitness rank ties must be average or ordinal, got {ties!r}")
    return (rankdata(better, method="average") - 1) / max(fit.size - 1, 1)


def _sign(direction):
    if direction not in ("maximize", "minimize"):
        raise ValueError(f"fitness direction must be maximize or minimize, got {direction!r}")
    return 1 if direction == "maximize" else -1


def build_one(task, algo, seed, rec=None, direction="maximize", record=RECORD, run=None):
    """Run JSON of version 1.1.0 (docs/run-format.md) for one recorded run of the dissertation,
    with the default parameters and without the side files of export_extras. The recorded
    fitness is kept as it is; best_fitness and fitness_rank follow the direction. run is the
    optional run block (see run_block)."""
    source = run_file(task, algo, seed)
    if rec is None:
        rec = np.load(source)
    pops, fit = rec["populations"].astype(float), rec["fitnesses"].astype(float)
    _check_weight_dim(pops.shape[-1])
    return build_run(pops, fit, task=task, algo=algo, seed=seed, source=source,
                     params=parameters(pops.shape[0] - 1, seed), direction=direction, record=record, run=run)


def build_run(pops, fit, *, task, algo, seed, source, params, direction="maximize", record=None, run=None,
              manifest=None):
    """Run JSON of version 1.1.0 for the populations pops (T x N x d) and fitnesses fit (T x N),
    computed with the pipeline parameters params (see parameters) and recorded with them.
    source is the recorded archive and manifest its run.json, both hashed in provenance."""
    um, fd, st, fl, dec = (params[k] for k in ("umap", "field", "stability", "flow", "decimals"))
    grid = fd["grid"]
    z = core.joint_umap(pops, seed=um["random_state"], n_neighbors=um["n_neighbors"], min_dist=um["min_dist"],
                        metric=um["metric"])
    hexpos = core.hex_declutter(z, params["declutter"]["marker_frac"], params["declutter"]["density_neighbours"])
    tr = core.collect_transitions(z, hexpos, grid)
    best = fit.max(axis=1) if _sign(direction) > 0 else fit.min(axis=1)
    # fitness rank over ALL individuals of the run, as in the dissertation
    flat = fitness_rank(fit, direction, params["fitness_rank"]["ties"])
    stability = {k: st[k] for k in ("min_window_transitions", "lower_percentile", "same_sign_fraction",
                                    "angle_percentile", "max_angle_deg")}
    wins, flows, by_window = {}, {}, {}
    for name, span in fd["windows"].items():
        if name == "rule":
            continue
        ts = list(range(*span))
        f = core.window_field(tr, ts, grid, min_cnt=fd["min_count"], min_nt=fd["min_transitions"],
                              n_boot=st["n_boot"], block=st["block"], seed=st["seed"], **stability)
        wins[name] = field_json(f, dec)
        by_window[name] = cell_counts(f.tier)
        gx, gy, U, V, S, bw = core.smoothed_flow(tr, ts, hexpos, fl["n"], fl["bandwidth_grid"],
                                                 bandwidth_cells=fl["bandwidth_cells"])
        flows[name] = {"u": nn(U, dec["flow.fields.u"]), "v": nn(V, dec["flow.fields.v"]),
                       "s": nn(S, dec["flow.fields.s"])}
    md, spread, occ = core.summary_stats(z, tr, grid)
    k = dec["summary"]
    out = {
        "schema_version": SCHEMA_VERSION,
        "task": task, "algo": algo, "seed": seed, "source": Path(source).name,
        "T": int(z.shape[0]), "N": int(z.shape[1]), "grid": grid,
        "z": nn(z, dec["z"]), "hex": nn(hexpos, dec["hex"]),
        "fitness_rank": [round(float(x), dec["fitness_rank"]) for x in flat],
        "best_fitness": nn(best, dec["best_fitness"]), "mean_fitness": nn(fit.mean(1), dec["mean_fitness"]),
        "xc": nn(0.5 * (tr.edges_x[:-1] + tr.edges_x[1:]), dec["xc"]),
        "yc": nn(0.5 * (tr.edges_y[:-1] + tr.edges_y[1:]), dec["yc"]),
        "edges_x": nn(tr.edges_x, dec["edges_x"]), "edges_y": nn(tr.edges_y, dec["edges_y"]),
        "windows": wins,
        "flow": {"n": fl["n"], "gx": nn(gx, dec["flow.gx"]), "gy": nn(gy, dec["flow.gy"]),
                 "bandwidth": round(float(bw), dec["flow.bandwidth"]), "fields": flows},
        "summary": {"mean_displacement": round(md, k), "spread": round(spread, k), "occupied": round(occ, k),
                    **by_window["all"], "by_window": by_window},
        "parameters": params,
        "provenance": provenance(source, record, manifest),
    }
    if run is not None:
        out["run"] = run
    return out


def main():
    global RUNS, OUT, WEIGHTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=OUT, help="output folder of the run JSON files (site/data)")
    ap.add_argument("--weights", type=Path, default=WEIGHTS, help="output folder of the MNIST int8 weights")
    ap.add_argument("--only", help="build a single id, e.g. moons_ga_42")
    ap.add_argument("--tasks", nargs="*", help="restrict to these tasks")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--extras-only", action="store_true", help="add weights/fitness/dataset to already built runs")
    mode.add_argument("--force", action="store_true", help="rebuild selected runs even if their JSON already exists")
    args = ap.parse_args()
    RUNS, OUT, WEIGHTS = args.runs, args.out, args.weights
    OUT.mkdir(parents=True, exist_ok=True)
    index = run_index()
    for entry in index:
        name, task, algo, seed = entry["id"], entry["task"], entry["algo"], entry["seed"]
        if (args.tasks and task not in args.tasks) or (args.only and name != args.only):
            continue
        path = OUT / f"{name}.json"
        if args.extras_only:
            export_extras(task, algo, seed, name)
            print("extras", name, flush=True)
        elif args.force or not path.exists():
            with np.load(run_file(task, algo, seed)) as rec:
                d = build_one(task, algo, seed, rec=rec)
                export_extras(task, algo, seed, name, d, rec=rec)
            path.write_text(json.dumps(d, separators=(",", ":")))
            print("built", name, flush=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
