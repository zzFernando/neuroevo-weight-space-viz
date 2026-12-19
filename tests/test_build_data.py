import hashlib
import inspect
import json
import sys

import numpy as np
import pytest

import build_data
import verify_data

pytestmark = pytest.mark.filterwarnings("error")


def _patch_paths(monkeypatch, tmp_path):
    out = tmp_path / "site_data"
    weights = tmp_path / "weights"
    runs = tmp_path / "runs"
    out.mkdir()
    weights.mkdir()
    runs.mkdir()
    monkeypatch.setattr(build_data, "OUT", out)
    monkeypatch.setattr(build_data, "WEIGHTS", weights)
    monkeypatch.setattr(build_data, "RUNS", runs)
    monkeypatch.setattr(build_data, "export_mnist_data", lambda seed: None)
    return out, weights, runs


def test_export_extras_2d_valid_and_zero(monkeypatch, tmp_path):
    out, _, runs = _patch_paths(monkeypatch, tmp_path)

    # Valid non-zero 2D population (G=2, N=3, D=48)
    rng = np.random.default_rng(0)
    pops = rng.normal(0.0, 0.5, size=(2, 3, 48)).astype(np.float32)
    fit = rng.uniform(0.0, 1.0, size=(2, 3)).astype(np.float32)
    np.savez(runs / "moons_cma_es_seed0.npz", populations=pops, fitnesses=fit)
    np.savez(runs / "moons_data_seed0.npz", X=np.zeros((4, 2)), y=np.zeros(4, dtype=int))

    d = build_data.export_extras("moons", "cma", 0, "moons_cma_0", d={})
    expected_scale = float(np.abs(pops).max()) / 32767.0
    assert d["wscale"] == pytest.approx(expected_scale)
    q = np.frombuffer((out / "moons_cma_0.w.bin").read_bytes(), dtype="<i2").reshape(pops.shape)
    assert np.allclose(q * d["wscale"], pops, atol=expected_scale / 2 + 1e-7, rtol=0)

    # All-zero 2D population: scale falls back to 1.0, no NaN/warning
    zero_pops = np.zeros((2, 3, 48), dtype=np.float32)
    np.savez(runs / "moons_cma_es_seed1.npz", populations=zero_pops, fitnesses=fit)
    np.savez(runs / "moons_data_seed1.npz", X=np.zeros((4, 2)), y=np.zeros(4, dtype=int))

    d_zero = build_data.export_extras("moons", "cma", 1, "moons_cma_1", d={})
    assert d_zero["wscale"] == 1.0
    q_zero = np.frombuffer((out / "moons_cma_1.w.bin").read_bytes(), dtype="<i2")
    assert np.all(q_zero == 0)


def test_export_extras_mnist_zero_and_tiny_scale(monkeypatch, tmp_path):
    _, weights, runs = _patch_paths(monkeypatch, tmp_path)

    dim = 3176
    pops = np.zeros((1, 2, dim), dtype=np.float32)
    # Individual 0: all zero in both layers
    # Individual 1: tiny non-zero in layer 1 (scale < 5e-8), normal in layer 2 (>= 1e-3)
    pops[0, 1, 0] = 1e-8 * 127.0
    pops[0, 1, 784 * 4] = 0.0011764123 * 127.0
    pops[0, 1, 1] = -12.6e-8
    pops[0, 1, 784 * 4 + 1] = -0.0011764123 * 12.6
    fit = np.zeros((1, 2), dtype=np.float32)
    np.savez(runs / "mnist_cma_es_seed0.npz", populations=pops, fitnesses=fit)

    d = build_data.export_extras("mnist", "cma", 0, "mnist_cma_0", d={})
    assert d["hid"] == 4
    # Individual 0: both scales fall back to 1.0
    assert d["wq"][0] == 1.0
    assert d["wq"][1] == 1.0
    # Individual 1: tiny layer-1 scale is preserved with significant digits (not rounded to 0)
    assert d["wq"][2] == pytest.approx(1e-8, rel=1e-6)
    # Individual 1: layer-2 scale >= 1e-3 pins round(v, 7) behaviour
    assert d["wq"][3] == 0.0011764

    q = np.frombuffer((weights / "mnist_cma_0.w8.bin").read_bytes(), dtype=np.int8).reshape(1, 2, dim)
    assert np.all(q[0, 0] == 0)
    assert q[0, 1, 0] == 127
    assert q[0, 1, 784 * 4] == 127
    for layer, scale, original_scale in (
        (slice(0, 784 * 4), d["wq"][2], 1e-8),
        (slice(784 * 4, None), d["wq"][3], 0.0011764123),
    ):
        # Account for nearest-integer quantization and rounding the exported scale.
        bound = original_scale / 2 + 127 * abs(scale - original_scale)
        np.testing.assert_allclose(q[0, 1, layer] * scale, pops[0, 1, layer], atol=bound, rtol=0)


def test_export_extras_unknown_dimension_raises(monkeypatch, tmp_path):
    _, _, runs = _patch_paths(monkeypatch, tmp_path)
    pops = np.zeros((1, 2, 100), dtype=np.float32)
    fit = np.zeros((1, 2), dtype=np.float32)
    np.savez(runs / "mnist_cma_es_seed0.npz", populations=pops, fitnesses=fit)

    with pytest.raises(ValueError, match="Unsupported weight dimension"):
        build_data.export_extras("mnist", "cma", 0, "mnist_cma_0", d={})


def test_windows_for_derives_thirds_and_validates():
    assert build_data.windows_for(79) == build_data.WINDOWS
    assert build_data.windows_for(10) == {"all": None, "early": (0, 4), "middle": (4, 7), "late": (7, 10)}
    with pytest.raises(ValueError, match="at least 3 transitions"):
        build_data.windows_for(2)


def test_build_one_fitness_rank(monkeypatch, tmp_path):
    _, _, runs = _patch_paths(monkeypatch, tmp_path)
    rng = np.random.default_rng(1)
    pops = rng.normal(0.0, 1.0, size=(5, 4, 48)).astype(np.float32)
    fit = np.array([[19, 0, 6, 2], [10, 3, 15, 9], [4, 12, 7, 13], [14, 1, 16, 8], [11, 18, 5, 17]])
    np.savez(runs / "moons_cma_es_seed0.npz", populations=pops, fitnesses=fit)
    monkeypatch.setattr(build_data.core, "joint_umap", lambda w, **kw: w[..., :2])

    d = build_data.build_one("moons", "cma", 0)
    assert d["fitness_rank"] == [round(rank / 19, 3) for rank in fit.ravel()]


def test_fitness_rank_averages_ties_and_handles_one_individual():
    fit = np.array([[3.0, 1.0, 3.0], [2.0, 3.0, 0.0]])
    assert build_data.fitness_rank(fit).tolist() == [0.8, 0.2, 0.8, 0.4, 0.8, 0.0]
    assert build_data.fitness_rank(fit[:, ::-1]).tolist() == [0.8, 0.2, 0.8, 0.0, 0.8, 0.4]
    assert build_data.fitness_rank(np.array([[0.5]])).tolist() == [0.0]


def test_fitness_rank_matches_the_previous_ranks_without_ties():
    fit = np.random.default_rng(3).normal(size=(6, 7))
    previous = fit.ravel().argsort().argsort() / (fit.size - 1)
    np.testing.assert_allclose(build_data.fitness_rank(fit), previous, rtol=0, atol=1e-12)


def test_build_one_seeds_the_bootstrap_with_the_dissertation_state(monkeypatch, tmp_path):
    _, _, runs = _patch_paths(monkeypatch, tmp_path)
    pops = np.random.default_rng(2).normal(0.0, 1.0, size=(7, 4, 48)).astype(np.float32)
    np.savez(runs / "moons_cma_es_seed123.npz", populations=pops, fitnesses=np.zeros((7, 4)))
    monkeypatch.setattr(build_data.core, "joint_umap", lambda w, **kw: w[..., :2])
    seeds = []
    window_field = build_data.core.window_field

    def spy(*args, **kwargs):
        seeds.append(kwargs.get("seed"))
        return window_field(*args, **kwargs)

    monkeypatch.setattr(build_data.core, "window_field", spy)
    build_data.build_one("moons", "cma", 123)
    assert seeds == [20260714 + 123] * 4


@pytest.mark.parametrize(
    ("args", "rebuilt"),
    [
        (["--tasks", "moons"], set()),
        (["--tasks", "moons", "--force"], {"moons_ga_42", "moons_cma_42"}),
        (["--only", "moons_ga_42", "--force"], {"moons_ga_42"}),
    ],
)
def test_main_rebuilds_selected_runs_and_writes_full_index(monkeypatch, tmp_path, args, rebuilt):
    out, _, runs = _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(build_data, "TASKS", ["moons", "blobs"])
    monkeypatch.setattr(build_data, "SEEDS", [42])
    monkeypatch.setattr(build_data, "task_algos", lambda task: ["ga", "cma"] if task == "moons" else ["ga"])
    expected = [
        {"id": "moons_ga_42", "task": "moons", "algo": "ga", "seed": 42},
        {"id": "moons_cma_42", "task": "moons", "algo": "cma", "seed": 42},
        {"id": "blobs_ga_42", "task": "blobs", "algo": "ga", "seed": 42},
    ]
    source = runs / "record.npz"
    np.savez(source, marker=1)
    for entry in expected:
        (out / f"{entry['id']}.json").write_text('{"stale":true}')
    (out / "index.json").write_text(json.dumps(expected[:1]))
    monkeypatch.setattr(sys, "argv", ["build_data.py", *args])
    monkeypatch.setattr(build_data, "run_file", lambda task, algo, seed: source)
    monkeypatch.setattr(build_data, "build_one", lambda task, algo, seed, rec: {"marker": int(rec["marker"])})

    def export_extras(task, algo, seed, name, d, rec):
        d["extras"] = int(rec["marker"])

    monkeypatch.setattr(build_data, "export_extras", export_extras)

    build_data.main()

    assert json.loads((out / "index.json").read_text()) == expected
    assert verify_data.verify_index(out) == expected
    for entry in expected:
        name = entry["id"]
        assert json.loads((out / f"{name}.json").read_text()) == (
            {"marker": 1, "extras": 1} if name in rebuilt else {"stale": True}
        )


def _synthetic_build(monkeypatch, tmp_path, direction="maximize", run=None):
    """build_one and export_extras of a synthetic 2D run, with the UMAP replaced by a fixed
    float32 projection of the weights (as joint_umap returns float32)."""
    out, _, runs = _patch_paths(monkeypatch, tmp_path)
    rng = np.random.default_rng(5)
    T, N = 16, 12
    pops = rng.normal(0.0, 1.0, size=(T, N, 48)).astype(np.float32)
    # a drifting cluster between two fixed individuals, so that some cells are eligible
    pops[:, 2:, :2] = rng.normal(0.0, 0.05, size=(T, N - 2, 2)) + np.linspace(0, 0.3, T)[:, None, None]
    pops[:, 0, :2], pops[:, 1, :2] = -2.0 + 0.01 * pops[:, 0, 2:4], 2.0 + 0.01 * pops[:, 1, 2:4]
    fit = rng.normal(size=(T, N)).astype(np.float32)
    fit[3, :2] = fit[3, 2]  # ties
    np.savez(runs / "moons_simple_ga_tuned_seed7.npz", populations=pops, fitnesses=fit,
             parent_index=np.vstack([-np.ones((1, N), int), rng.integers(0, N, size=(T - 1, N))]))
    np.savez(runs / "moons_data_seed7.npz", X=rng.normal(size=(4, 2)), y=np.array([0, 1, 0, 1]))
    monkeypatch.setattr(build_data.core, "joint_umap",
                        lambda w, **kw: (w[..., :2] * np.float32(1.37)).astype(np.float32))
    d = build_data.build_one("moons", "ga", 7, direction=direction, run=run)
    build_data.export_extras("moons", "ga", 7, "moons_ga_7", d)
    return json.loads(json.dumps(d)), pops, fit, out


def _run_block(direction):
    block, record = build_data.run_block({
        "schema_version": "1.0.0", "id": "moons_ga_7", "title": "Synthetic", "data": "run.npz",
        "task": "moons", "algorithm": {"name": "simple_ga"}, "seed": 7,
        "fitness": {"name": "loss" if direction == "minimize" else "negative loss", "direction": direction},
        "genome": {"kind": "real", "dimension": 48},
        "dataset": {"kind": "points2d", "file": "data.npz"}, "record": "10.5281/zenodo.1",
    })
    return block, record


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_build_writes_a_valid_version_1_1_file(monkeypatch, tmp_path, direction):
    from neuroevo_field import validate_output as _validate

    run = _run_block(direction)[0] if direction == "minimize" else None
    d, _, fit, out = _synthetic_build(monkeypatch, tmp_path, direction, run)
    assert _validate(d) == []
    assert d["schema_version"] == "1.1.0" and next(iter(d)) == "schema_version"
    assert d["files"] == {"weights": "moons_ga_7.w.bin", "dataset": "data_moons_7.json"}
    assert all((out / name).exists() for name in d["files"].values())
    best = fit.max(1) if direction == "maximize" else fit.min(1)
    assert d["best_fitness"] == build_data.nn(best, 4)
    assert d["fitness"] == build_data.nn(fit, 4)  # recorded values, never negated
    ranks = np.array(d["fitness_rank"])
    assert ranks[np.argmax(fit) if direction == "maximize" else np.argmin(fit)] == 1.0
    by_window = d["summary"]["by_window"]
    assert by_window["all"]["eligible_cells"] > 0 and by_window["all"]["stable_cells"] > 0
    assert {k: d["summary"][k] for k in by_window["all"]} == by_window["all"]


def test_by_window_counts_the_tiers_of_each_period():
    tier = [0, 1, 2, 3, 3, 1, 0]
    assert build_data.cell_counts(tier) == {"supported_cells": 5, "eligible_cells": 3, "stable_cells": 2}


def test_parameters_record_the_values_used(monkeypatch, tmp_path):
    seeds = []
    window_field = build_data.core.window_field

    def spy(tr, ts, grid, **kwargs):
        seeds.append((ts[0], ts[-1] + 1, grid, kwargs["seed"]))
        return window_field(tr, ts, grid, **kwargs)

    monkeypatch.setattr(build_data.core, "window_field", spy)
    d, *_ = _synthetic_build(monkeypatch, tmp_path)
    p = d["parameters"]
    assert p["field"]["windows"] == {"rule": "thirds_earliest_first", "all": [0, 15], "early": [0, 5],
                                     "middle": [5, 10], "late": [10, 15]}
    assert seeds == [(a, b, 22, 20260714 + 7) for a, b in ([0, 15], [0, 5], [5, 10], [10, 15])]
    assert p["stability"]["seed"] == p["stability"]["seed_base"] + d["seed"] == 20260721
    assert (p["field"]["min_count"], p["field"]["min_transitions"]) == (10, 5)
    assert (p["stability"]["n_boot"], p["stability"]["block"]) == (500, 5)
    assert p["declutter"]["marker_frac"] == 0.0105
    assert p["flow"]["n"] == d["flow"]["n"] == 32 and p["field"]["grid"] == d["grid"] == 22
    assert p["decimals"] == build_data.DECIMALS


def test_recorded_parameters_are_the_defaults_of_core():
    def default(fn, name):
        return inspect.signature(fn).parameters[name].default

    core = build_data.core
    assert (build_data.MIN_COUNT, build_data.MIN_TRANSITIONS) == (default(core.window_field, "min_cnt"),
                                                                 default(core.window_field, "min_nt"))
    assert (build_data.N_BOOT, build_data.BLOCK) == (default(core.stable_cells, "n_boot"),
                                                     default(core.stable_cells, "block"))
    assert build_data.MARKER_FRAC == default(core.hex_declutter, "marker_frac")


def _decimals_of(d, path):
    node = d
    parts = path.split(".")
    if parts[0] == "summary":
        return [d["summary"][k] for k in ("mean_displacement", "spread", "occupied")]
    if parts[0] == "windows":
        return [x for w in d["windows"].values() for x in w[parts[1]]]
    if parts[:2] == ["flow", "fields"]:
        return [x for w in d["flow"]["fields"].values() for x in w[parts[2]]]
    for part in parts:
        node = node[part]
    return node if isinstance(node, list) else [node]


def test_exported_values_have_at_most_their_declared_decimals(monkeypatch, tmp_path):
    d, *_ = _synthetic_build(monkeypatch, tmp_path)
    for path, k in d["parameters"]["decimals"].items():
        values = [x for x in _decimals_of(d, path) if x is not None]
        assert values, path
        assert all(round(x, k) == x for x in values), path


def test_fields_reproduce_from_the_exported_z(monkeypatch, tmp_path):
    d, *_ = _synthetic_build(monkeypatch, tmp_path)
    z = np.array(d["z"]).reshape(d["T"], d["N"], 2)
    tr = build_data.core.collect_transitions(z, z, d["grid"])
    for name, span in d["parameters"]["field"]["windows"].items():
        if name == "rule":
            continue
        f = build_data.core.window_field(tr, list(range(*span)), d["grid"], seed=d["parameters"]["stability"]["seed"])
        w = d["windows"][name]
        assert f.count.astype(int).ravel().tolist() == w["count"]
        assert f.tier.astype(int).ravel().tolist() == w["tier"]


def test_provenance_hashes_the_input_and_records_the_software(monkeypatch, tmp_path):
    d, *_ = _synthetic_build(monkeypatch, tmp_path)
    prov = d["provenance"]
    source = build_data.RUNS / "moons_simple_ga_tuned_seed7.npz"
    assert prov["input"] == {"file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                             "record": "10.5281/zenodo.24443810"}
    assert set(prov["software"]) == {"python", "numpy", "scipy", "umap-learn", "numba"}
    assert prov["software"]["numpy"] == np.__version__
    assert prov["generator"]["name"] == "neuroevo-vis" and prov["generator"]["version"]
    assert "created" not in prov  # byte-identical rebuilds


def test_run_block_drops_the_paths_of_the_manifest():
    block, record = _run_block("minimize")
    assert "data" not in block and "record" not in block and "schema_version" not in block
    assert block["dataset"] == {"kind": "points2d"} and record == "10.5281/zenodo.1"


def test_fitness_rank_follows_the_direction():
    fit = np.array([[3.0, 1.0, 3.0], [2.0, 3.0, 0.0]])
    assert build_data.fitness_rank(fit, "minimize").tolist() == [0.2, 0.8, 0.2, 0.6, 0.2, 1.0]
    with pytest.raises(ValueError, match="maximize or minimize"):
        build_data.fitness_rank(fit, "up")
