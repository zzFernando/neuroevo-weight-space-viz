"""The command line tool on synthetic recorded runs (docs/run-format.md, sections 2 to 4).

The joint UMAP is replaced by a fixed projection of the weights, so the tests need neither the
run bundle nor a UMAP fit.
"""
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

import build_data
import neuroevo_field as nf

pytestmark = pytest.mark.filterwarnings("error")
ROOT = Path(__file__).resolve().parent.parent


def _projection(w, **kw):
    return (w[..., :2] * np.float32(1.37)).astype(np.float32)


@pytest.fixture(autouse=True)
def _no_umap(monkeypatch):
    monkeypatch.setattr(build_data.core, "joint_umap", _projection)


def _arrays(T=16, N=12, d=48, seed=5):
    rng = np.random.default_rng(seed)
    pops = rng.normal(0.0, 1.0, size=(T, N, d)).astype(np.float32)
    # a drifting cluster between two fixed individuals, so that some cells are eligible
    pops[:, 2:, :2] = rng.normal(0.0, 0.05, size=(T, N - 2, 2)) + np.linspace(0, 0.3, T)[:, None, None]
    pops[:, 0, :2], pops[:, 1, :2] = -2.0 + 0.01 * pops[:, 0, 2:4], 2.0 + 0.01 * pops[:, 1, 2:4]
    fit = rng.normal(size=(T, N)).astype(np.float32)
    parent = np.vstack([-np.ones((1, N), np.int64), rng.integers(0, N, size=(T - 1, N))])
    return {"populations": pops, "fitnesses": fit, "parent_index": parent}


def _manifest(**changes):
    m = {
        "schema_version": "1.0.0", "id": "synthetic_ga_7", "title": "Synthetic run", "data": "run.npz",
        "task": "moons", "algorithm": {"name": "simple_ga", "config": {"mutation_std": 0.1}}, "seed": 7,
        "generations": 16, "population_size": 12,
        "fitness": {"name": "negative loss", "direction": "maximize"},
        "genome": {"kind": "real", "dimension": 48},
        "network": {"layers": [2, 16, 1], "activation": "tanh", "output": "logit", "bias": False,
                    "input_scaling": "none"},
        "dataset": {"kind": "points2d", "file": "data.npz"},
        "record": "10.5281/zenodo.1",
    }
    m.update(changes)
    return m


def _write(folder, manifest=None, arrays=None, dataset=None):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = _manifest() if manifest is None else manifest
    arrays = _arrays() if arrays is None else arrays
    (folder / "run.json").write_text(json.dumps(manifest))
    np.savez(folder / "run.npz", **arrays)
    if dataset is None:
        rng = np.random.default_rng(1)
        dataset = {"X": rng.normal(size=(6, 2)).astype(np.float32), "y": np.array([0, 1, 0, 1, 1, 0], np.float32)}
    np.savez(folder / "data.npz", **dataset)
    return folder


def _messages(folder):
    return [(i.rule, i.message) for i in nf.validate(folder).issues]


# ---------------------------------------------------------------------- validate
def test_a_valid_run_has_no_issues(tmp_path):
    assert _messages(_write(tmp_path / "run")) == []
    assert nf.main(["validate", str(tmp_path / "run" / "run.json")]) == 0


def _set(path, value):
    def change(m):
        node = m
        for part in path[:-1]:
            node = node[part]
        if value is _DELETE:
            del node[path[-1]]
        else:
            node[path[-1]] = value
    return change


_DELETE = object()


@pytest.mark.parametrize(("change", "rule", "message"), [
    (_set(["schema_version"], "2.1.0"), "V2",
     "run.json: schema_version 2.1.0 is not supported; this tool reads major version 1"),
    (_set(["title"], _DELETE), "V3", "run.json: missing required field title"),
    (_set(["fitness", "direction"], _DELETE), "V3", "run.json: missing required field fitness.direction"),
    (_set(["fitness", "direction"], "up"), "V4", 'run.json: fitness.direction must be maximize or minimize, got "up"'),
    (_set(["seed"], -1), "V4", "run.json: seed must be an integer >= 0, got -1"),
    (_set(["network", "bias"], True), "V4", "run.json: network.bias must be false, got true"),
    (_set(["id"], "Run 1"), "V5", "run.json: id must match ^[a-z0-9][a-z0-9_-]{0,63}$, got Run 1"),
    (_set(["data"], "missing.npz"), "V6", "missing.npz: file not found"),
    (_set(["dataset", "file"], "nowhere.npz"), "V6", "nowhere.npz: file not found"),
    (_set(["genome", "dimension"], 40), "V16", "run.json: genome.dimension is 40, but populations has d = 48"),
    (_set(["generations"], 80), "V16", "run.json: generations is 80, but populations has T = 16"),
    (_set(["population_size"], 50), "V16", "run.json: population_size is 50, but populations has N = 12"),
    (_set(["network", "layers"], [2, 8, 1]), "V19",
     "run.json: network.layers [2, 8, 1] imply 24 weights without biases, but d = 48"),
    (_set(["parameters"], {"umap": {"n_neighbors": 1}}), "V23",
     "run.json: parameters.umap.n_neighbors must be an integer >= 2, got 1"),
    (_set(["parameters"], {"stability": {"same_sign_fraction": 1.5}}), "V23",
     "run.json: parameters.stability.same_sign_fraction must be a number >= 0 and <= 1, got 1.5"),
    (_set(["parameters"], {"transport": {"cost": "euclidean"}}), "V23",
     'run.json: parameters.transport.cost must be sqeuclidean, got "euclidean"'),
    (_set(["parameters"], {"stability": {"seed": 3}}), "V23",
     "run.json: parameters.stability.seed must be seed_base + seed = 20260721, got 3"),
    (_set(["parameters"], {"field": {"windows": {"early": [0, 4]}}}), "V23",
     "run.json: parameters.field.windows.early must be [0, 5], the span of the rule thirds_earliest_first, got [0, 4]"),
    (_set(["parameters"], {"umap": {"spread": 1}}), "V23",
     "run.json: parameters.umap.spread must be one of the keys n_neighbors, min_dist, metric, random_state and input, "
     "got an unknown key"),
    (_set(["parameters"], {"decimals": {"fitness": 2}}), "V23",
     "run.json: parameters.decimals.fitness must be equal to decimals.best_fitness = 4, got 2"),
    (_set(["parameters"], {"bootstrap": {}}), "V23",
     "run.json: parameters.bootstrap must be one of the keys umap, transport, field, stability, declutter, flow, "
     "fitness_rank and decimals, got an unknown key"),
    (_set(["parameters"], {"decimals": {"zz": 3}}), "V23",
     "run.json: parameters.decimals.zz must be one of the keys z, hex, fitness_rank, best_fitness, mean_fitness, "
     "fitness, xc, yc, edges_x, edges_y, windows.u, windows.v, windows.disp, flow.gx, flow.gy, flow.bandwidth, "
     "flow.fields.u, flow.fields.v, flow.fields.s and summary, got an unknown key"),
    (_set(["network", "layers"], [2, 4, 4, 1]), "W4",
     "run.json: the viewer renders the networks [2, 16, 1] and [784, h, 10] only; the network block is kept, "
     "but no network feature is shown"),
    (_set(["network"], _DELETE), "W5",
     "run.json: the dataset block needs a network block of a matching architecture to enable a feature"),
])
def test_manifest_rules_report_their_message(tmp_path, change, rule, message):
    manifest = _manifest()
    change(manifest)
    if rule == "W4":
        manifest["genome"]["dimension"] = 2 * 4 + 4 * 4 + 4
        arrays = _arrays(d=28)
    else:
        arrays = None
    issues = _messages(_write(tmp_path / "run", manifest, arrays))
    assert (rule, message) in issues, issues


def test_manifest_that_is_not_an_object(tmp_path):
    folder = _write(tmp_path / "run")
    (folder / "run.json").write_text("[1, 2]")
    assert _messages(folder) == [("V1", "run.json: not a JSON object (got list)")]
    (folder / "run.json").write_text("{")
    assert _messages(folder)[0][1].startswith("run.json: not a JSON object (Expecting property name")


def _with(key, value):
    arrays = _arrays()
    if value is _DELETE:
        del arrays[key]
    else:
        arrays[key] = value
    return arrays


def _nan_at(g, i):
    pops = _arrays()["populations"]
    pops[g, i, 3] = np.nan
    pops[g + 1, 0, :2] = np.inf
    return pops


def _bad_parent():
    p = _arrays()["parent_index"].copy()
    p[4, 2] = 12
    return p


@pytest.mark.parametrize(("arrays", "rule", "message"), [
    (_with("fitnesses", _DELETE), "V8", "run.npz: missing required array fitnesses"),
    (_with("populations", np.zeros((16, 12, 48), np.int32)), "V9",
     "run.npz: populations must be a floating-point array, got int32"),
    (_with("populations", np.zeros((16, 576))), "V10", "run.npz: populations must have shape T x N x d, got 16 x 576"),
    (_with("fitnesses", np.zeros((16, 11))), "V11", "run.npz: fitnesses must have shape 16 x 12, got 16 x 11"),
    (_with("populations", _nan_at(2, 5)), "V12",
     "run.npz: populations contains 3 non-finite values, the first at generation 2, individual 5"),
    (_with("parent_index", np.zeros((16, 12))), "V17",
     "run.npz: parent_index must be an integer array of shape 16 x 12, got float64 16 x 12"),
    (_with("parent_index", _bad_parent()), "V18",
     "run.npz: parent_index must be -1 in generation 0 and in [0, 12) afterwards; the first violation is at "
     "generation 4, individual 2"),
    ({**_arrays(), "metadata_json": np.array("{}"), "ask_keys": np.zeros(3)}, "W3",
     "run.npz: arrays metadata_json and ask_keys are not used by version 1 and are ignored"),
])
def test_array_rules_report_their_message(tmp_path, arrays, rule, message):
    issues = _messages(_write(tmp_path / "run", arrays=arrays))
    assert (rule, message) in issues, issues


def test_non_finite_fitnesses_of_another_shape_do_not_stop_validation(tmp_path):
    arrays = {"populations": np.zeros((16, 12, 48), np.int32), "fitnesses": np.array([np.nan, 1.0])}
    assert [rule for rule, _ in _messages(_write(tmp_path / "run", arrays=arrays))] == ["V9"]


def _small(T, N):
    a = _arrays()
    return {"populations": a["populations"][:T, :N], "fitnesses": a["fitnesses"][:T, :N]}


@pytest.mark.parametrize(("T", "N", "expected"), [
    (3, 12, [("V13", "run.npz: T = 3 generations; at least 4 (3 transitions) are needed for the early, middle and "
                     "late periods")]),
    (4, 1, [("V14", "run.npz: N = 1 individuals per generation; at least 2 are needed"),
            ("V15", "run.npz: T x N = 4 points; UMAP with n_neighbors = 15 needs more than 15"),
            ("W1", "run.npz: T = 4; no window has the 5 transitions that eligibility and the stability test need, "
                   "so no cell can be eligible or stable")]),
    (6, 12, [("W2", "run.npz: T = 6; the periods early, middle and late have fewer than 5 transitions and cannot "
                    "have eligible or stable cells")]),
    (15, 12, [("W2", "run.npz: T = 15; the periods late have fewer than 5 transitions and cannot have eligible or "
                     "stable cells")]),
    (16, 12, []),
])
def test_size_rules_follow_the_thresholds(tmp_path, T, N, expected):
    manifest = _manifest(generations=T, population_size=N)
    assert _messages(_write(tmp_path / "run", manifest, _small(T, N))) == expected


def test_thresholds_follow_the_overrides(tmp_path):
    manifest = _manifest(generations=10, population_size=8,
                         parameters={"field": {"min_transitions": 3}, "stability": {"min_window_transitions": 3},
                                     "umap": {"n_neighbors": 80}})
    issues = _messages(_write(tmp_path / "run", manifest, _small(10, 8)))
    assert issues == [("V15", "run.npz: T x N = 80 points; UMAP with n_neighbors = 80 needs more than 80")]
    manifest["parameters"] = {"field": {"min_transitions": 10}}
    issues = _messages(_write(tmp_path / "run", manifest, _small(10, 8)))
    assert issues == [("W1", "run.npz: T = 10; no window has the 10 transitions that eligibility and the stability "
                             "test need, so no cell can be eligible or stable")]


@pytest.mark.parametrize(("kind", "dataset", "rule", "message"), [
    ("points2d", {"X": np.zeros((4, 2))}, "V20", "data.npz: a dataset needs arrays X and y with the same number of rows"),
    ("points2d", {"X": np.zeros((4, 2)), "y": np.zeros(3)}, "V20",
     "data.npz: a dataset needs arrays X and y with the same number of rows"),
    ("points2d", {"X": np.zeros((4, 3)), "y": np.zeros(4)}, "V21",
     "data.npz: a points2d dataset needs X of shape M x 2 and labels 0 and 1 in y"),
    ("points2d", {"X": np.zeros((4, 2)), "y": np.array([0, 1, 2, 1])}, "V21",
     "data.npz: a points2d dataset needs X of shape M x 2 and labels 0 and 1 in y"),
    ("mnist", {"X": np.zeros((3000, 784)), "y": np.zeros(3000, np.uint8)}, "V22",
     "data.npz: an mnist dataset needs X of type uint8 and shape 3000 x 784 and labels 0 to 9 in y of type uint8"),
])
def test_dataset_rules_report_their_message(tmp_path, kind, dataset, rule, message):
    manifest = _manifest(dataset={"kind": kind, "file": "data.npz"})
    issues = _messages(_write(tmp_path / "run", manifest, dataset=dataset))
    assert (rule, message) in issues, issues


def test_pickled_archive_is_rejected(tmp_path):
    folder = _write(tmp_path / "run")
    np.savez(folder / "run.npz", populations=np.array([{"a": 1}], dtype=object), fitnesses=np.zeros((2, 2)))
    assert ("V7", "run.npz: not a readable NPZ archive without pickled objects") in _messages(folder)
    (folder / "run.npz").write_text("not an archive")
    assert _messages(folder) == [("V7", "run.npz: not a readable NPZ archive without pickled objects")]


def test_every_violation_is_reported_in_rule_order(tmp_path):
    manifest = _manifest(title=3, seed="7", generations=80)
    del manifest["algorithm"]
    issues = _messages(_write(tmp_path / "run", manifest, {**_arrays(), "extra": np.zeros(1)}))
    assert [rule for rule, _ in issues] == ["V3", "V4", "V4", "V16", "W3"]
    assert nf.main(["validate", str(tmp_path / "run")]) == 1


# ------------------------------------------------------------------------- build
def _build(tmp_path, manifest=None, arrays=None, dataset=None):
    folder = _write(tmp_path / "run", manifest, arrays, dataset)
    out = tmp_path / "out"
    assert nf.main(["build", str(folder), "--out", str(out)]) == 0
    rid = (manifest or _manifest())["id"]
    return json.loads((out / f"{rid}.json").read_text()), folder, out


def test_build_writes_a_valid_file_with_its_side_files(tmp_path):
    d, folder, out = _build(tmp_path)
    assert nf.validate_output(d) == []
    assert d["schema_version"] == "1.1.0" and (d["task"], d["algo"], d["seed"]) == ("moons", "simple_ga", 7)
    assert d["source"] == "run.npz" and (d["T"], d["N"]) == (16, 12)
    assert d["files"] == {"weights": "synthetic_ga_7.w.bin", "dataset": "synthetic_ga_7.data.json"}
    assert sorted(p.name for p in out.iterdir()) == ["synthetic_ga_7.data.json", "synthetic_ga_7.json",
                                                     "synthetic_ga_7.w.bin"]
    arrays = _arrays()
    data, scale = build_data.int16_weights(arrays["populations"])
    assert (out / "synthetic_ga_7.w.bin").read_bytes() == data and d["wscale"] == scale
    assert d["parent"] == arrays["parent_index"].ravel().tolist()
    assert d["fitness"] == build_data.nn(arrays["fitnesses"], 4)
    run = d["run"]
    assert run["id"] == "synthetic_ga_7" and run["dataset"] == {"kind": "points2d"} and "data" not in run
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert d["provenance"]["input"] == {"file": "run.npz", "sha256": sha(folder / "run.npz"),
                                        "manifest_sha256": sha(folder / "run.json"), "record": "10.5281/zenodo.1"}


def test_build_with_default_parameters_equals_build_data(tmp_path):
    """The tool and build_data.py share the output code: same arrays, same field."""
    d, folder, _ = _build(tmp_path)
    arrays = _arrays()
    ref = build_data.build_run(arrays["populations"].astype(float), arrays["fitnesses"].astype(float),
                               task="moons", algo="simple_ga", seed=7, source=folder / "run.npz",
                               params=build_data.parameters(15, 7))
    ref = json.loads(json.dumps(ref))
    for key in ref:
        if key != "provenance":
            assert d[key] == ref[key], key


def test_build_records_and_uses_every_override(tmp_path, monkeypatch):
    calls = {}

    def umap(w, **kw):
        calls["umap"] = kw
        return _projection(w)

    window_field = build_data.core.window_field

    def spy(tr, ts, grid, **kw):
        calls.setdefault("window_field", []).append((grid, kw))
        return window_field(tr, ts, grid, **kw)

    monkeypatch.setattr(build_data.core, "joint_umap", umap)
    monkeypatch.setattr(build_data.core, "window_field", spy)
    overrides = {
        "umap": {"n_neighbors": 8, "min_dist": 0.3, "metric": "manhattan", "random_state": 3},
        "field": {"grid": 12, "min_count": 4, "min_transitions": 3},
        "stability": {"n_boot": 40, "block": 2, "seed_base": 100, "min_window_transitions": 4,
                      "lower_percentile": 5, "same_sign_fraction": 0.9, "angle_percentile": 90, "max_angle_deg": 60},
        "declutter": {"marker_frac": 0.02, "density_neighbours": 6},
        "flow": {"n": 16, "bandwidth_cells": 2.0, "bandwidth_grid": 10},
        "fitness_rank": {"ties": "ordinal"},
        "decimals": {"z": 4, "summary": 2, "fitness": 3, "best_fitness": 3},
    }
    d, *_ = _build(tmp_path, _manifest(parameters=overrides))
    p = d["parameters"]
    for block, values in overrides.items():
        assert {k: p[block][k] for k in values} == values, block
    assert p["stability"]["seed"] == 107 and p["field"]["windows"]["early"] == [0, 5]
    assert calls["umap"] == {"seed": 3, "n_neighbors": 8, "min_dist": 0.3, "metric": "manhattan"}
    grid, kw = calls["window_field"][0]
    assert grid == 12 and kw == {"min_cnt": 4, "min_nt": 3, "n_boot": 40, "block": 2, "seed": 107,
                                 "min_window_transitions": 4, "lower_percentile": 5, "same_sign_fraction": 0.9,
                                 "angle_percentile": 90, "max_angle_deg": 60}
    assert d["grid"] == 12 and len(d["xc"]) == 12 and d["flow"]["n"] == 16 and len(d["flow"]["gx"]) == 16
    assert all(round(x, 4) == x for x in d["z"]) and any(round(x, 3) != x for x in d["z"])
    assert nf.validate_output(d) == []


def test_build_of_a_minimized_fitness(tmp_path):
    manifest = _manifest(fitness={"name": "loss", "direction": "minimize"})
    d, *_ = _build(tmp_path, manifest)
    fit = _arrays()["fitnesses"]
    assert d["best_fitness"] == build_data.nn(fit.min(1), 4)
    assert d["fitness_rank"][int(np.argmin(fit))] == 1.0
    assert d["run"]["fitness"]["direction"] == "minimize"


def test_build_of_an_mnist_run(tmp_path):
    rng = np.random.default_rng(2)
    a = _arrays(T=6, N=4, d=784 * 4 + 4 * 10)
    manifest = _manifest(id="digits", generations=6, population_size=4, genome={"kind": "real", "dimension": 3176},
                         network={"layers": [784, 4, 10], "activation": "tanh", "output": "softmax", "bias": False,
                                  "input_scaling": "fan_in"},
                         dataset={"kind": "mnist", "file": "data.npz"})
    del manifest["task"]
    dataset = {"X": rng.integers(0, 256, size=(3000, 784), dtype=np.uint8),
               "y": rng.integers(0, 10, size=3000, dtype=np.uint8)}
    d, _, out = _build(tmp_path, manifest, {k: a[k] for k in ("populations", "fitnesses")}, dataset)
    assert d["task"] == "digits" and d["hid"] == 4 and "wscale" not in d and "parent" not in d
    assert d["files"] == {"weights_int8": "digits.w8.bin", "mnist": "digits.mnist.bin"}
    data, wq = build_data.int8_weights(a["populations"], 4)
    assert (out / "digits.w8.bin").read_bytes() == data and d["wq"] == wq
    assert (out / "digits.mnist.bin").read_bytes() == build_data.mnist_bytes(dataset["X"], dataset["y"])


def test_build_writes_no_side_file_without_a_rendered_network(tmp_path):
    manifest = _manifest(genome={"kind": "real", "dimension": 48})
    del manifest["network"], manifest["dataset"]
    d, _, out = _build(tmp_path, manifest)
    assert d["files"] == {} and "wscale" not in d
    assert [p.name for p in out.iterdir()] == ["synthetic_ga_7.json"]


def test_build_writes_nothing_when_its_output_is_invalid(tmp_path, monkeypatch, capsys):
    build_run = build_data.build_run

    def broken(*args, **kwargs):
        out = build_run(*args, **kwargs)
        out["summary"]["stable_cells"] += 1
        return out

    monkeypatch.setattr(build_data, "build_run", broken)
    folder = _write(tmp_path / "run")
    assert nf.main(["build", str(folder), "--out", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()
    assert "summary.stable_cells disagrees with the tiers" in capsys.readouterr().err


def test_build_stops_on_validation_errors(tmp_path):
    folder = _write(tmp_path / "run", _manifest(seed=-1))
    assert nf.main(["build", str(folder), "--out", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


def test_pyproject_declares_the_entry_point():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    module, _, attr = project["project"]["scripts"]["neuroevo-field"].partition(":")
    assert getattr(__import__(module), attr) is nf.main
    assert set(project["tool"]["setuptools"]["py-modules"]) == {"core", "build_data", "neuroevo_field"}
